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
/*
 * backprojector.cpp
 *
 *  Created on: 24 Aug 2010
 *      Author: scheres
 */

#include "src/backprojector.h"
#include "src/blush_daemon.h"
#include "src/cpu_skip_align_kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/cuda/vdam_gpu_mstep.h"
#endif

namespace
{
typedef uint64_t __attribute__((may_alias)) aliased_u64;
typedef uint32_t __attribute__((may_alias)) aliased_u32;

inline void atomicAddRfloat(double *addr, double val)
{
	if (val == 0.0) return;
	aliased_u64 *uaddr = reinterpret_cast<aliased_u64 *>(addr);
	uint64_t expected = __atomic_load_n(uaddr, __ATOMIC_RELAXED);
	for (;;)
	{
		double cur;
		std::memcpy(&cur, &expected, sizeof(double));
		double next = cur + val;
		uint64_t desired;
		std::memcpy(&desired, &next, sizeof(double));
		if (__atomic_compare_exchange_n(uaddr, &expected, desired,
		                                true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
			return;
	}
}

inline void atomicAddRfloat(float *addr, float val)
{
	if (val == 0.0f) return;
	aliased_u32 *uaddr = reinterpret_cast<aliased_u32 *>(addr);
	uint32_t expected = __atomic_load_n(uaddr, __ATOMIC_RELAXED);
	for (;;)
	{
		float cur;
		std::memcpy(&cur, &expected, sizeof(float));
		float next = cur + val;
		uint32_t desired;
		std::memcpy(&desired, &next, sizeof(float));
		if (__atomic_compare_exchange_n(uaddr, &expected, desired,
		                                true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
			return;
	}
}

inline void atomicAddComplex(Complex &dst, const Complex &val)
{
	atomicAddRfloat(&dst.real, val.real);
	atomicAddRfloat(&dst.imag, val.imag);
}
} // anonymous namespace

#ifdef TIMING
	#define RCTIC(timer,label) (timer.tic(label))
    #define RCTOC(timer,label) (timer.toc(label))
#else
	#define RCTIC(timer,label)
    #define RCTOC(timer,label)
#endif



void BackProjector::initialiseDataAndWeight(int current_size)
{

	initialiseData(current_size);
	weight.resizeNoCp(data.ndim, data.zdim, data.ydim, data.xdim);
	weight.xinit = data.xinit;
	weight.yinit = data.yinit;
	weight.zinit = data.zinit;

}

void BackProjector::initZeros(int current_size)
{

	initialiseDataAndWeight(current_size);
	data.initZeros();
	weight.initZeros();
}

void BackProjector::backproject2Dto3D(const MultidimArray<Complex > &f2d,
  	                              const Matrix2D<RFLOAT> &A,
                                      const MultidimArray<RFLOAT> *Mweight,
                                      RFLOAT r_ewald_sphere, bool is_positive_curvature,
                                      Matrix2D<RFLOAT>* magMatrix,
                                      bool thread_safe)
{
	RFLOAT m00, m10, m01, m11;

	if (magMatrix != 0)
	{
		m00 = (*magMatrix)(0,0);
		m10 = (*magMatrix)(1,0);
		m01 = (*magMatrix)(0,1);
		m11 = (*magMatrix)(1,1);
	}
	else
	{
		m00 = 1.0;
		m10 = 0.0;
		m01 = 0.0;
		m11 = 1.0;
	}

	// Use the inverse matrix
	Matrix2D<RFLOAT> Ainv;
	Ainv = A.inv();

	// Go from the 2D slice coordinates to the 3D coordinates
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	// max_r2 and min_r2_nn are defined in 3D-space
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	const int min_r2_nn = ROUND(r_min_nn * padding_factor) * ROUND(r_min_nn * padding_factor);

	// precalculated coefficients for ellipse determination (see further down)

	// first, make sure A contains 2D distortion (lowercase 2D, uppercase 3D):
	const RFLOAT Am_Xx = Ainv(0,0) * m00 + Ainv(0,1) * m10;
	const RFLOAT Am_Xy = Ainv(0,0) * m01 + Ainv(0,1) * m11;
	const RFLOAT Am_Yx = Ainv(1,0) * m00 + Ainv(1,1) * m10;
	const RFLOAT Am_Yy = Ainv(1,0) * m01 + Ainv(1,1) * m11;
	const RFLOAT Am_Zx = Ainv(2,0) * m00 + Ainv(2,1) * m10;
	const RFLOAT Am_Zy = Ainv(2,0) * m01 + Ainv(2,1) * m11;

	// next, precompute (Am)^t Am into AtA:
	const RFLOAT AtA_xx = Am_Xx * Am_Xx + Am_Yx * Am_Yx + Am_Zx * Am_Zx;
	const RFLOAT AtA_xy = Am_Xx * Am_Xy + Am_Yx * Am_Yy + Am_Zx * Am_Zy;
	const RFLOAT AtA_yy = Am_Xy * Am_Xy + Am_Yy * Am_Yy + Am_Zy * Am_Zy;
	const RFLOAT AtA_xy2 = AtA_xy * AtA_xy;

//#define DEBUG_BACKP
#ifdef DEBUG_BACKP
	std::cerr << " XSIZE(f2d)= "<< XSIZE(f2d) << std::endl;
	std::cerr << " YSIZE(f2d)= "<< YSIZE(f2d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " r_max= "<< r_max << std::endl;
	std::cerr << " Ainv= " << Ainv << std::endl;
#endif

	// precalculate inverse of Ewald sphere diameter
	RFLOAT inv_diam_ewald = (r_ewald_sphere > 0.0)? 1.0 / (2.0 * r_ewald_sphere) : 0.0;

	if (!is_positive_curvature)
	{
		inv_diam_ewald *= -1.0;
	}

	const int s  = YSIZE(f2d);
	const int sh = XSIZE(f2d);

	for (int i = 0; i < s; i++)
	{
		int y, first_allowed_x;

		if (i < sh)
		{
			y = i;
			first_allowed_x = 0;
		}
		else
		{
			y = i - s;
			// x == 0 plane is stored twice in the FFTW format. Don't set it twice in backprojection!
			first_allowed_x = 1;
		}

		// Only iterate over the ellipse in the 2D-image corresponding to the sphere in 3D.
		// Find the x-range inside that ellipse for every given y:
		// |A*v|^2 <= R^2    (for v = (x,y)^t)
		// = v^t A^t A v =: v^t AtA v
		//   <=>
		// (AtA_xx) x^2 + (2 AtA_xy y) x + (AtA_yy y^2 - R^2) <= 0   (quadratic eq. in x)
		//   <=>
		// x in [q - d, q + d],
		// where: q := -AtA_xy y / AtA_xx,
		//        d := sqrt((AtA_xy y)^2 - AtA_xx (AtA_yy y^2 - R^2)) / AtA_xx

		RFLOAT discr = AtA_xy2 * y * y - AtA_xx * (AtA_yy * y * y - max_r2);

		if (discr < 0.0) continue; // no points inside ellipse for this y

		RFLOAT d = sqrt(discr) / AtA_xx;
		RFLOAT q = - AtA_xy * y / AtA_xx;

		int first_x = CEIL(q - d);
		int last_x = FLOOR(q + d);

		if (first_x < first_allowed_x) first_x = first_allowed_x;
		if (last_x > sh - 1) last_x = sh - 1;

		for (int x = first_x; x <= last_x; x++)
		{
			// Get the value from the input image
			Complex my_val = DIRECT_A2D_ELEM(f2d, i, x);

			RFLOAT my_weight;

			// Get the weight
			if (Mweight != NULL)
			{
				my_weight = DIRECT_A2D_ELEM(*Mweight, i, x);
			}
			else
			{
				my_weight = 1.0;
			}

			if (my_weight <= 0.) continue;

			/*
			In our implementation, (x, y) are not scaled because:

			x_on_ewald = x * r / sqrt(x * x + y * y + r * r)
			           = x / sqrt(1 + (x * x + y * y) / (r * r))
			           ~ x * (1 - (x * x + y * y) / (2 * r * r) + O(1/r^4)) # binomial expansion
			           = x + O(1/r^2)

			same for y_on_ewald

			z_on_ewald = r - r * r / sqrt(x * x + y * y + r * r)
			           ~ r - r * (1 - (x * x + y * y) / (2 * r * r) + O(1/r^4)) # binomial expansion
			           = (x * x + y * y) / (2 * r) + O(1/r^3)

			The error is < 0.0005 reciprocal voxel even for extreme cases
			like 200kV, 1500 A particle, 1 A / pix.
			*/

			// Get logical coordinates in the 3D map.
			// Make sure that the Ewald sphere is spherical even under anisotropic mag
			// by first undistorting (x,y) to obtain the true frequencies (xu,yu)

			RFLOAT xu = m00 * x + m01 * y;
			RFLOAT yu = m10 * x + m11 * y;

			RFLOAT z_on_ewaldp = inv_diam_ewald * (xu * xu + yu * yu);

			RFLOAT xp = Ainv(0,0) * xu + Ainv(0,1) * yu + Ainv(0,2) * z_on_ewaldp;
			RFLOAT yp = Ainv(1,0) * xu + Ainv(1,1) * yu + Ainv(1,2) * z_on_ewaldp;
			RFLOAT zp = Ainv(2,0) * xu + Ainv(2,1) * yu + Ainv(2,2) * z_on_ewaldp;

			double r2_3D = xp*xp + yp*yp + zp*zp;

			// redundant:
			if (r2_3D > max_r2)
			{
				continue;
			}

			if (interpolator == TRILINEAR || r2_3D < min_r2_nn)
			{
				bool is_neg_x;

				// Only asymmetric half is stored
				if (xp < 0)
				{
					// Get complex conjugated hermitian symmetry pair
					xp = -xp;
					yp = -yp;
					zp = -zp;
					is_neg_x = true;
				}
				else
				{
					is_neg_x = false;
				}

				// Trilinear interpolation (with physical coords)
				// Subtract STARTINGY and STARTINGZ to accelerate access to data (STARTINGX=0)
				// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
				int x0 = FLOOR(xp);
				RFLOAT fx = xp - x0;
				int x1 = x0 + 1;

				int y0 = FLOOR(yp);
				RFLOAT fy = yp - y0;
				y0 -=  STARTINGY(data);
				int y1 = y0 + 1;

				int z0 = FLOOR(zp);
				RFLOAT fz = zp - z0;
				z0 -= STARTINGZ(data);
				int z1 = z0 + 1;

				if (x0 < 0 || x0+1 >= data.xdim
				 || y0 < 0 || y0+1 >= data.ydim
				 || z0 < 0 || z0+1 >= data.zdim)
				{
					continue;
				}

				RFLOAT mfx = 1. - fx;
				RFLOAT mfy = 1. - fy;
				RFLOAT mfz = 1. - fz;

				RFLOAT dd000 = mfz * mfy * mfx;
				RFLOAT dd001 = mfz * mfy *  fx;
				RFLOAT dd010 = mfz *  fy * mfx;
				RFLOAT dd011 = mfz *  fy *  fx;
				RFLOAT dd100 =  fz * mfy * mfx;
				RFLOAT dd101 =  fz * mfy *  fx;
				RFLOAT dd110 =  fz *  fy * mfx;
				RFLOAT dd111 =  fz *  fy *  fx;

				if (is_neg_x)
				{
					my_val = conj(my_val);
				}

				if (thread_safe)
				{
					atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y0, x0), dd000 * my_val);
					atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y0, x1), dd001 * my_val);
					atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y1, x0), dd010 * my_val);
					atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y1, x1), dd011 * my_val);
					atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y0, x0), dd100 * my_val);
					atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y0, x1), dd101 * my_val);
					atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y1, x0), dd110 * my_val);
					atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y1, x1), dd111 * my_val);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y0, x0), dd000 * my_weight);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y0, x1), dd001 * my_weight);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y1, x0), dd010 * my_weight);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y1, x1), dd011 * my_weight);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y0, x0), dd100 * my_weight);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y0, x1), dd101 * my_weight);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y1, x0), dd110 * my_weight);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y1, x1), dd111 * my_weight);
				}
				else
				{
					// Store slice in 3D weighted sum
					DIRECT_A3D_ELEM(data, z0, y0, x0) += dd000 * my_val;
					DIRECT_A3D_ELEM(data, z0, y0, x1) += dd001 * my_val;
					DIRECT_A3D_ELEM(data, z0, y1, x0) += dd010 * my_val;
					DIRECT_A3D_ELEM(data, z0, y1, x1) += dd011 * my_val;
					DIRECT_A3D_ELEM(data, z1, y0, x0) += dd100 * my_val;
					DIRECT_A3D_ELEM(data, z1, y0, x1) += dd101 * my_val;
					DIRECT_A3D_ELEM(data, z1, y1, x0) += dd110 * my_val;
					DIRECT_A3D_ELEM(data, z1, y1, x1) += dd111 * my_val;
					// Store corresponding weights
					DIRECT_A3D_ELEM(weight, z0, y0, x0) += dd000 * my_weight;
					DIRECT_A3D_ELEM(weight, z0, y0, x1) += dd001 * my_weight;
					DIRECT_A3D_ELEM(weight, z0, y1, x0) += dd010 * my_weight;
					DIRECT_A3D_ELEM(weight, z0, y1, x1) += dd011 * my_weight;
					DIRECT_A3D_ELEM(weight, z1, y0, x0) += dd100 * my_weight;
					DIRECT_A3D_ELEM(weight, z1, y0, x1) += dd101 * my_weight;
					DIRECT_A3D_ELEM(weight, z1, y1, x0) += dd110 * my_weight;
					DIRECT_A3D_ELEM(weight, z1, y1, x1) += dd111 * my_weight;
				}

			} // endif TRILINEAR
			else if (interpolator == NEAREST_NEIGHBOUR )
			{
				int x0 = ROUND(xp);
				int y0 = ROUND(yp);
				int z0 = ROUND(zp);

				bool is_neg_x;

				if (x0 < 0)
				{
					// Get complex conjugated hermitian symmetry pair
					x0 = -x0;
					y0 = -y0;
					z0 = -z0;
					is_neg_x = true;
				}
				else
				{
					is_neg_x = false;
				}

				const int xr = x0 - STARTINGX(data);
				const int yr = y0 - STARTINGY(data);
				const int zr = z0 - STARTINGZ(data);

				if (xr < 0 || xr >= data.xdim
				 || yr < 0 || yr >= data.ydim
				 || zr < 0 || zr >= data.zdim)
				{
					continue;
				}

				const Complex add_val = is_neg_x ? conj(my_val) : my_val;
				if (thread_safe)
				{
					atomicAddComplex(DIRECT_A3D_ELEM(data, zr, yr, xr), add_val);
					atomicAddRfloat(&DIRECT_A3D_ELEM(weight, zr, yr, xr), my_weight);
				}
				else
				{
					DIRECT_A3D_ELEM(data, zr, yr, xr) += add_val;
					DIRECT_A3D_ELEM(weight, zr, yr, xr) += my_weight;
				}
			} // endif NEAREST_NEIGHBOUR
			else
			{
				REPORT_ERROR("FourierInterpolator::backproject%%ERROR: unrecognized interpolator ");
			}
		} // endif x-loop
	} // endif y-loop
}

void BackProjector::backproject1Dto2D(const MultidimArray<Complex > &f1d,
                                      const Matrix2D<RFLOAT> &A,
                                      const MultidimArray<RFLOAT> *Mweight,
                                      bool thread_safe)
{
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	const int r_max_src = XSIZE(f1d) - 1;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	// currently not used for some reason
	//const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

	for (int x = 0; x <= r_max_src; x++)
	{
		RFLOAT my_weight;

		if (Mweight != NULL)
		{
			my_weight = DIRECT_A1D_ELEM(*Mweight, x);

			if (my_weight <= 0.) continue;
		}
		else
		{
			my_weight = 1.;
		}

		Complex my_val = DIRECT_A1D_ELEM(f1d, x);

		// Get logical coordinates in the 3D map
		RFLOAT xp = Ainv(0,0) * x;
		RFLOAT yp = Ainv(1,0) * x;

		const RFLOAT r_ref_2 = xp*xp + yp*yp;

		if (r_ref_2 > r_max_ref_2) continue;

		if (interpolator == TRILINEAR /* && r_ref_2 < r_min_NN_ref_2*/)
		{
			// Only asymmetric half is stored
			const bool is_neg_x = xp < 0;

			if (is_neg_x)
			{
				// Get complex conjugated hermitian symmetry pair
				xp = -xp;
				yp = -yp;
			}

			// Trilinear interpolation (with physical coords)
			// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
			// In that way use DIRECT_A2D_ELEM, rather than A2D_ELEM
			const int x0 = FLOOR(xp);
			const RFLOAT fx = xp - x0;
			const int x1 = x0 + 1;

			int y0 = FLOOR(yp);
			const RFLOAT fy = yp - y0;
			y0 -=  STARTINGY(data);
			const int y1 = y0 + 1;

			const RFLOAT mfx = 1. - fx;
			const RFLOAT mfy = 1. - fy;

			const RFLOAT dd00 = mfy * mfx;
			const RFLOAT dd01 = mfy *  fx;
			const RFLOAT dd10 =  fy * mfx;
			const RFLOAT dd11 =  fy *  fx;

			if (is_neg_x)
			{
				my_val = conj(my_val);
			}

			if (thread_safe)
			{
				atomicAddComplex(DIRECT_A2D_ELEM(data, y0, x0), dd00 * my_val);
				atomicAddComplex(DIRECT_A2D_ELEM(data, y0, x1), dd01 * my_val);
				atomicAddComplex(DIRECT_A2D_ELEM(data, y1, x0), dd10 * my_val);
				atomicAddComplex(DIRECT_A2D_ELEM(data, y1, x1), dd11 * my_val);
				atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y0, x0), dd00 * my_weight);
				atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y0, x1), dd01 * my_weight);
				atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y1, x0), dd10 * my_weight);
				atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y1, x1), dd11 * my_weight);
			}
			else
			{
				// Store slice in 3D weighted sum
				DIRECT_A2D_ELEM(data, y0, x0) += dd00 * my_val;
				DIRECT_A2D_ELEM(data, y0, x1) += dd01 * my_val;
				DIRECT_A2D_ELEM(data, y1, x0) += dd10 * my_val;
				DIRECT_A2D_ELEM(data, y1, x1) += dd11 * my_val;

				// Store corresponding weights
				DIRECT_A2D_ELEM(weight, y0, x0) += dd00 * my_weight;
				DIRECT_A2D_ELEM(weight, y0, x1) += dd01 * my_weight;
				DIRECT_A2D_ELEM(weight, y1, x0) += dd10 * my_weight;
				DIRECT_A2D_ELEM(weight, y1, x1) += dd11 * my_weight;
			}

		} // endif TRILINEAR
		else if (interpolator == NEAREST_NEIGHBOUR )
		{
			const int x0 = ROUND(xp);
			const int y0 = ROUND(yp);

			if (x0 < 0)
			{
				if (thread_safe)
				{
					atomicAddComplex(A2D_ELEM(data, -y0, -x0), conj(my_val));
					atomicAddRfloat(&A2D_ELEM(weight, -y0, -x0), my_weight);
				}
				else
				{
					A2D_ELEM(data, -y0, -x0) += conj(my_val);
					A2D_ELEM(weight, -y0, -x0) += my_weight;
				}
			}
			else
			{
				if (thread_safe)
				{
					atomicAddComplex(A2D_ELEM(data, y0, x0), my_val);
					atomicAddRfloat(&A2D_ELEM(weight, y0, x0), my_weight);
				}
				else
				{
					A2D_ELEM(data, y0, x0) += my_val;
					A2D_ELEM(weight, y0, x0) += my_weight;
				}
			}
		} // endif NEAREST_NEIGHBOUR
		else
		{
			REPORT_ERROR("FourierInterpolator::backproject1Dto2D%%ERROR: unrecognized interpolator ");
		}
	} // endif x-loop
}

void BackProjector::backrotate2D(const MultidimArray<Complex > &f2d,
                                 const Matrix2D<RFLOAT> &A,
                                 const MultidimArray<RFLOAT> *Mweight,
                                 Matrix2D<RFLOAT>* magMatrix,
                                 bool thread_safe)
{
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	RFLOAT m00, m10, m01, m11;

	if (magMatrix != 0)
	{
		m00 = (*magMatrix)(0,0);
		m10 = (*magMatrix)(1,0);
		m01 = (*magMatrix)(0,1);
		m11 = (*magMatrix)(1,1);
	}
	else
	{
		m00 = 1.0;
		m10 = 0.0;
		m01 = 0.0;
		m11 = 1.0;
	}

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	int min_r2_nn = r_min_nn * r_min_nn * padding_factor * padding_factor;

	// precalculated coefficients for ellipse determination (see further down)

	// first, make sure A contains 2D distortion (lowercase 2D, uppercase 3D):
	const RFLOAT Am_Xx = Ainv(0,0) * m00 + Ainv(0,1) * m10;
	const RFLOAT Am_Xy = Ainv(0,0) * m01 + Ainv(0,1) * m11;
	const RFLOAT Am_Yx = Ainv(1,0) * m00 + Ainv(1,1) * m10;
	const RFLOAT Am_Yy = Ainv(1,0) * m01 + Ainv(1,1) * m11;

	// next, precompute (Am)^t Am into AtA:
	const RFLOAT AtA_xx = Am_Xx * Am_Xx + Am_Yx * Am_Yx;
	const RFLOAT AtA_xy = Am_Xx * Am_Xy + Am_Yx * Am_Yy;
	const RFLOAT AtA_yy = Am_Xy * Am_Xy + Am_Yy * Am_Yy;
	const RFLOAT AtA_xy2 = AtA_xy * AtA_xy;

//#define DEBUG_BACKROTATE
#ifdef DEBUG_BACKROTATE
    std::cerr << " XSIZE(f2d)= "<< XSIZE(f2d) << std::endl;
    std::cerr << " YSIZE(f2d)= "<< YSIZE(f2d) << std::endl;
    std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
    std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
    std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
    std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
    std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
    std::cerr << " max_r= "<< r_max << std::endl;
    std::cerr << " Ainv= " << Ainv << std::endl;
#endif
	const int s  = YSIZE(f2d);
	const int sh = XSIZE(f2d);

	for (int i = 0; i < s; i++)
	{
		int y, first_allowed_x;

		if (i < sh)
		{
			y = i;
			first_allowed_x = 0;
		}
		else
		{
			y = i - s;
			// x == 0 plane is stored twice in the FFTW format. Don't set it twice in backprojection!
			first_allowed_x = 1;
		}

		// Only iterate over the ellipse in the 2D-image corresponding to the sphere in 3D.
		// Find the x-range inside that ellipse for every given y:
		// |A*v|^2 <= R^2    (for v = (x,y)^t)
		// = v^t A^t A v =: v^t AtA v
		//   <=>
		// (AtA_xx) x^2 + (2 AtA_xy y) x + (AtA_yy y^2 - R^2) <= 0   (quadratic eq. in x)
		//   <=>
		// x in [q - d, q + d],
		// where: q := -AtA_xy y / AtA_xx,
		//        d := sqrt((AtA_xy y)^2 - AtA_xx (AtA_yy y^2 - R^2)) / AtA_xx

		RFLOAT discr = AtA_xy2 * y*y - AtA_xx * (AtA_yy * y*y - r_max_ref_2);

		if (discr < 0.0) continue; // no points inside ellipse for this y

		RFLOAT d = sqrt(discr) / AtA_xx;
		RFLOAT q = - AtA_xy * y / AtA_xx;

		int first_x = CEIL(q - d);
		int last_x = FLOOR(q + d);

		if (first_x < first_allowed_x) first_x = first_allowed_x;
		if (last_x > sh - 1) last_x = sh - 1;

		for (int x = first_x; x <= last_x; x++)
		{
			RFLOAT my_weight;

			if (Mweight != NULL)
			{
				my_weight = DIRECT_A2D_ELEM(*Mweight, i, x);

				if (my_weight <= 0.f) continue;
			}
			else
			{
				my_weight = 1.;
			}

			// Get the relevant value in the input image
			Complex my_val = DIRECT_A2D_ELEM(f2d, i, x);

			// Get logical coordinates in the 3D map
			RFLOAT xu = m00 * x + m01 * y;
			RFLOAT yu = m10 * x + m11 * y;

			RFLOAT xp = Ainv(0,0) * xu + Ainv(0,1) * yu;
			RFLOAT yp = Ainv(1,0) * xu + Ainv(1,1) * yu;

			RFLOAT r_ref_2 = xp * xp + yp * yp;

			if (interpolator == TRILINEAR || r_ref_2 < min_r2_nn)
			{
				const bool is_neg_x = xp < 0;
				// Only asymmetric half is stored
				if (is_neg_x)
				{
					// Get complex conjugated hermitian symmetry pair
					xp = -xp;
					yp = -yp;
				}

				// Trilinear interpolation (with physical coords)
				// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
				// In that way use DIRECT_A2D_ELEM, rather than A2D_ELEM
				const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - x0;
				const int x1 = x0 + 1;

				int y0 = FLOOR(yp);
				const RFLOAT fy = yp - y0;
				y0 -=  STARTINGY(data);
				const int y1 = y0 + 1;

				const RFLOAT mfx = 1. - fx;
				const RFLOAT mfy = 1. - fy;

				const RFLOAT dd00 = mfy * mfx;
				const RFLOAT dd01 = mfy *  fx;
				const RFLOAT dd10 =  fy * mfx;
				const RFLOAT dd11 =  fy *  fx;

				if (is_neg_x)
				{
					my_val = conj(my_val);
				}

				if (thread_safe)
				{
					atomicAddComplex(DIRECT_A2D_ELEM(data, y0, x0), dd00 * my_val);
					atomicAddComplex(DIRECT_A2D_ELEM(data, y0, x1), dd01 * my_val);
					atomicAddComplex(DIRECT_A2D_ELEM(data, y1, x0), dd10 * my_val);
					atomicAddComplex(DIRECT_A2D_ELEM(data, y1, x1), dd11 * my_val);
					atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y0, x0), dd00 * my_weight);
					atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y0, x1), dd01 * my_weight);
					atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y1, x0), dd10 * my_weight);
					atomicAddRfloat(&DIRECT_A2D_ELEM(weight, y1, x1), dd11 * my_weight);
				}
				else
				{
					// Store slice in 3D weighted sum
					DIRECT_A2D_ELEM(data, y0, x0) += dd00 * my_val;
					DIRECT_A2D_ELEM(data, y0, x1) += dd01 * my_val;
					DIRECT_A2D_ELEM(data, y1, x0) += dd10 * my_val;
					DIRECT_A2D_ELEM(data, y1, x1) += dd11 * my_val;

					// Store corresponding weights
					DIRECT_A2D_ELEM(weight, y0, x0) += dd00 * my_weight;
					DIRECT_A2D_ELEM(weight, y0, x1) += dd01 * my_weight;
					DIRECT_A2D_ELEM(weight, y1, x0) += dd10 * my_weight;
					DIRECT_A2D_ELEM(weight, y1, x1) += dd11 * my_weight;
				}

			} // endif TRILINEAR
			else if (interpolator == NEAREST_NEIGHBOUR )
			{
				const int x0 = ROUND(xp);
				const int y0 = ROUND(yp);

				if (x0 < 0)
				{
					if (thread_safe)
					{
						atomicAddComplex(A2D_ELEM(data, -y0, -x0), conj(my_val));
						atomicAddRfloat(&A2D_ELEM(weight, -y0, -x0), my_weight);
					}
					else
					{
						A2D_ELEM(data, -y0, -x0) += conj(my_val);
						A2D_ELEM(weight, -y0, -x0) += my_weight;
					}
				}
				else
				{
					if (thread_safe)
					{
						atomicAddComplex(A2D_ELEM(data, y0, x0), my_val);
						atomicAddRfloat(&A2D_ELEM(weight, y0, x0), my_weight);
					}
					else
					{
						A2D_ELEM(data, y0, x0) += my_val;
						A2D_ELEM(weight, y0, x0) += my_weight;
					}
				}
			} // endif NEAREST_NEIGHBOUR
			else
			{
				REPORT_ERROR("FourierInterpolator::backrotate2D%%ERROR: unrecognized interpolator ");
			}
		} // endif x-loop
	} // endif y-loop
}

void BackProjector::backrotate3D(const MultidimArray<Complex > &f3d,
                                 const Matrix2D<RFLOAT> &A,
                                 const MultidimArray<RFLOAT> *Mweight,
                                 bool thread_safe)
{
	// f3d should already be in the right size (ori_size,orihalfdim)
	// AND the points outside max_r should already be zero.

	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= (RFLOAT)padding_factor;  // take scaling into account directly

	const int r_max_src = XSIZE(f3d) - 1;
	const int r_max_src_2 = r_max_src * r_max_src;

	const int r_max_ref = r_max * padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const int r_min_NN_ref_2 = r_min_nn * r_min_nn * padding_factor * padding_factor;

//#define DEBUG_BACKROTATE
#ifdef DEBUG_BACKROTATE
	std::cerr << " XSIZE(f3d)= "<< XSIZE(f3d) << std::endl;
	std::cerr << " YSIZE(f3d)= "<< YSIZE(f3d) << std::endl;
	std::cerr << " XSIZE(data)= "<< XSIZE(data) << std::endl;
	std::cerr << " YSIZE(data)= "<< YSIZE(data) << std::endl;
	std::cerr << " STARTINGX(data)= "<< STARTINGX(data) << std::endl;
	std::cerr << " STARTINGY(data)= "<< STARTINGY(data) << std::endl;
	std::cerr << " STARTINGZ(data)= "<< STARTINGZ(data) << std::endl;
	std::cerr << " max_r= "<< r_max << std::endl;
	std::cerr << " Ainv= " << Ainv << std::endl;
#endif

	for (int k = 0; k < ZSIZE(f3d); k++)
	{
		int z, x_min;

		// Don't search beyond square with side max_r
		if (k <= r_max_src)
		{
			z = k;
			x_min = 0;
		}
		else
		{
			z = k - ZSIZE(f3d);
			/// TODO: still check this better in the 3D case!!!
			// x==0 (y,z)-plane is stored twice in the FFTW format. Don't set it twice in BACKPROJECTION!
			x_min = 1;
		}

		int z2 = z * z;

		for (int i = 0; i < YSIZE(f3d); i++)
		{
			int y = (i <= r_max_src)? i : i - YSIZE(f3d);
			int y2 = y * y;

			const RFLOAT yz2 = y2 + z2;

			// avoid negative square root
			if (yz2 > r_max_src_2) continue;

			const int x_max = FLOOR(sqrt(r_max_src_2 - yz2));

			for (int x = x_min; x <= x_max; x++)
			{
				// Get logical coordinates in the 3D map
				RFLOAT xp = Ainv(0,0) * x + Ainv(0,1) * y + Ainv(0,2) * z;
				RFLOAT yp = Ainv(1,0) * x + Ainv(1,1) * y + Ainv(1,2) * z;
				RFLOAT zp = Ainv(2,0) * x + Ainv(2,1) * y + Ainv(2,2) * z;

				const int r_ref_2 = xp*xp + yp*yp + zp*zp;

				if (r_ref_2 > r_max_ref_2) continue;

				RFLOAT my_weight;

				// Get the weight
				if (Mweight != NULL)
				{
					my_weight = DIRECT_A3D_ELEM(*Mweight, k, i, x);

					if (my_weight <= 0.) continue;
				}
				else
				{
					my_weight = 1.;
				}

				Complex my_val = DIRECT_A3D_ELEM(f3d, k, i, x);

				if (interpolator == TRILINEAR || r_ref_2 < r_min_NN_ref_2)
				{
					// Only asymmetric half is stored
					bool is_neg_x = xp < 0;

					if (is_neg_x)
					{
						// Get complex conjugated hermitian symmetry pair
						xp = -xp;
						yp = -yp;
						zp = -zp;
					}

					// Trilinear interpolation (with physical coords)
					// Subtract STARTINGY to accelerate access to data (STARTINGX=0)
					// In that way use DIRECT_A3D_ELEM, rather than A3D_ELEM
					const int x0 = FLOOR(xp);
					const RFLOAT fx = xp - x0;
					const int x1 = x0 + 1;

					int y0 = FLOOR(yp);
					const RFLOAT fy = yp - y0;
					y0 -=  STARTINGY(data);
					const int y1 = y0 + 1;

					int z0 = FLOOR(zp);
					const RFLOAT fz = zp - z0;
					z0 -=  STARTINGZ(data);
					const int z1 = z0 + 1;

					const RFLOAT mfx = 1. - fx;
					const RFLOAT mfy = 1. - fy;
					const RFLOAT mfz = 1. - fz;

					const RFLOAT dd000 = mfz * mfy * mfx;
					const RFLOAT dd001 = mfz * mfy *  fx;
					const RFLOAT dd010 = mfz *  fy * mfx;
					const RFLOAT dd011 = mfz *  fy *  fx;
					const RFLOAT dd100 =  fz * mfy * mfx;
					const RFLOAT dd101 =  fz * mfy *  fx;
					const RFLOAT dd110 =  fz *  fy * mfx;
					const RFLOAT dd111 =  fz *  fy *  fx;

					if (is_neg_x)
					{
						my_val = conj(my_val);
					}

					if (thread_safe)
					{
						atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y0, x0), dd000 * my_val);
						atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y0, x1), dd001 * my_val);
						atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y1, x0), dd010 * my_val);
						atomicAddComplex(DIRECT_A3D_ELEM(data, z0, y1, x1), dd011 * my_val);
						atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y0, x0), dd100 * my_val);
						atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y0, x1), dd101 * my_val);
						atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y1, x0), dd110 * my_val);
						atomicAddComplex(DIRECT_A3D_ELEM(data, z1, y1, x1), dd111 * my_val);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y0, x0), dd000 * my_weight);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y0, x1), dd001 * my_weight);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y1, x0), dd010 * my_weight);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z0, y1, x1), dd011 * my_weight);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y0, x0), dd100 * my_weight);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y0, x1), dd101 * my_weight);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y1, x0), dd110 * my_weight);
						atomicAddRfloat(&DIRECT_A3D_ELEM(weight, z1, y1, x1), dd111 * my_weight);
					}
					else
					{
						// Store slice in 3D weighted sum
						DIRECT_A3D_ELEM(data, z0, y0, x0) += dd000 * my_val;
						DIRECT_A3D_ELEM(data, z0, y0, x1) += dd001 * my_val;
						DIRECT_A3D_ELEM(data, z0, y1, x0) += dd010 * my_val;
						DIRECT_A3D_ELEM(data, z0, y1, x1) += dd011 * my_val;
						DIRECT_A3D_ELEM(data, z1, y0, x0) += dd100 * my_val;
						DIRECT_A3D_ELEM(data, z1, y0, x1) += dd101 * my_val;
						DIRECT_A3D_ELEM(data, z1, y1, x0) += dd110 * my_val;
						DIRECT_A3D_ELEM(data, z1, y1, x1) += dd111 * my_val;

						// Store corresponding weights
						DIRECT_A3D_ELEM(weight, z0, y0, x0) += dd000 * my_weight;
						DIRECT_A3D_ELEM(weight, z0, y0, x1) += dd001 * my_weight;
						DIRECT_A3D_ELEM(weight, z0, y1, x0) += dd010 * my_weight;
						DIRECT_A3D_ELEM(weight, z0, y1, x1) += dd011 * my_weight;
						DIRECT_A3D_ELEM(weight, z1, y0, x0) += dd100 * my_weight;
						DIRECT_A3D_ELEM(weight, z1, y0, x1) += dd101 * my_weight;
						DIRECT_A3D_ELEM(weight, z1, y1, x0) += dd110 * my_weight;
						DIRECT_A3D_ELEM(weight, z1, y1, x1) += dd111 * my_weight;
					}

				} // endif TRILINEAR
				else if (interpolator == NEAREST_NEIGHBOUR )
				{
					const int x0 = ROUND(xp);
					const int y0 = ROUND(yp);
					const int z0 = ROUND(zp);

					if (x0 < 0)
					{
						if (thread_safe)
						{
							atomicAddComplex(A3D_ELEM(data, -z0, -y0, -x0), conj(my_val));
							atomicAddRfloat(&A3D_ELEM(weight, -z0, -y0, -x0), my_weight);
						}
						else
						{
							A3D_ELEM(data, -z0, -y0, -x0) += conj(my_val);
							A3D_ELEM(weight, -z0, -y0, -x0) += my_weight;
						}
					}
					else
					{
						if (thread_safe)
						{
							atomicAddComplex(A3D_ELEM(data, z0, y0, x0), my_val);
							atomicAddRfloat(&A3D_ELEM(weight, z0, y0, x0), my_weight);
						}
						else
						{
							A3D_ELEM(data, z0, y0, x0) += my_val;
							A3D_ELEM(weight, z0, y0, x0) += my_weight;
						}
					}

				} // endif NEAREST_NEIGHBOUR
				else
				{
					REPORT_ERROR("BackProjector::backrotate3D%%ERROR: unrecognized interpolator ");
				}
			} // endif x-loop
		} // endif y-loop
	} // endif z-loop
}

// ============================================================================
// CPU-SA2: Hybrid contention-free multi-class CPU backprojection
// ============================================================================

void BPrefCoreBuffer::configure(int r)
{
	if (r <= 0)
	{
		r_core = dim_x = dim_y = dim_z = yxdim = 0;
		touched = false;
		data.clear();
		weight.clear();
		return;
	}
	if (r_core != r)
	{
		r_core = r;
		dim_x = r + 1;
		dim_y = 2 * r + 1;
		dim_z = 2 * r + 1;
		yxdim = dim_y * dim_x;
		touched = false;
		data.clear();
		weight.clear();
	}
	else
	{
		resetIfTouched();
	}
}

void BPrefCoreBuffer::ensureAllocated()
{
	if (r_core <= 0)
		return;
	const size_t n_vox = (size_t)dim_z * (size_t)dim_y * (size_t)dim_x;
	if (data.size() != n_vox)
	{
		data.assign(n_vox, Complex(0., 0.));
		weight.assign(n_vox, (RFLOAT)0.);
	}
	touched = true;
}

void BPrefCoreBuffer::resetIfTouched()
{
	if (!touched)
		return;
	if (!data.empty())
		std::memset(data.data(), 0, data.size() * sizeof(Complex));
	if (!weight.empty())
		std::memset(weight.data(), 0, weight.size() * sizeof(RFLOAT));
	touched = false;
}

void BPrefCoreBuffer::mergeInto(BackProjector &bp) const
{
	if (!touched || r_core <= 0 || data.empty() || bp.data.data == NULL)
		return;

	const int start_y = STARTINGY(bp.data);
	const int start_z = STARTINGZ(bp.data);
	const int mdlX = (int)bp.data.xdim;
	const int mdlY = (int)bp.data.ydim;
	const int mdlZ = (int)bp.data.zdim;
	const int lx_max = std::min(dim_x, mdlX);

	for (int cz = 0; cz < dim_z; cz++)
	{
		const int lz = cz - r_core;
		const int z_phys = lz - start_z;
		if (z_phys < 0 || z_phys >= mdlZ)
			continue;
		for (int cy = 0; cy < dim_y; cy++)
		{
			const int ly = cy - r_core;
			const int y_phys = ly - start_y;
			if (y_phys < 0 || y_phys >= mdlY)
				continue;
			const size_t c_row = (size_t)cz * (size_t)yxdim + (size_t)cy * (size_t)dim_x;
			Complex * __restrict__ dst_d = &DIRECT_A3D_ELEM(bp.data, z_phys, y_phys, 0);
			RFLOAT * __restrict__ dst_w = &DIRECT_A3D_ELEM(bp.weight, z_phys, y_phys, 0);
			const Complex * __restrict__ src_d = data.data() + c_row;
			const RFLOAT * __restrict__ src_w = weight.data() + c_row;
			for (int lx = 0; lx < lx_max; lx++)
			{
				dst_d[lx].real += src_d[lx].real;
				dst_d[lx].imag += src_d[lx].imag;
				dst_w[lx] += src_w[lx];
			}
		}
	}
}

void BPrefHybridContext::prepare(
		int num_threads,
		int num_classes,
		const std::vector<BackProjector> &BPrefs,
		int requested_r_core)
{
	const int nt = std::max(1, num_threads);
	const int nc = std::max(0, num_classes);

	if (nc != n_classes || !slab_locks)
	{
		n_classes = nc;
		if (nc > 0)
			slab_locks.reset(new BPrefZSlabLock[(size_t)nc * (size_t)N_Z_SLABS]);
		else
			slab_locks.reset();
	}

	int eff_r = requested_r_core;
	if (nc > 0 && !BPrefs.empty())
	{
		for (int c = 0; c < nc && c < (int)BPrefs.size(); c++)
		{
			if (BPrefs[c].ref_dim == 3 && BPrefs[c].data.data != NULL)
			{
				const int lim_x = (int)BPrefs[c].data.xdim - 1;
				const int lim_y = std::min((int)(-STARTINGY(BPrefs[c].data)), (int)(BPrefs[c].data.ydim + STARTINGY(BPrefs[c].data) - 1));
				const int lim_z = std::min((int)(-STARTINGZ(BPrefs[c].data)), (int)(BPrefs[c].data.zdim + STARTINGZ(BPrefs[c].data) - 1));
				eff_r = std::min(eff_r, std::min(lim_x, std::min(lim_y, lim_z)));
			}
		}
	}
	if (eff_r < 2)
		eff_r = 0;

	// Cap aggregate core memory at 512 MiB for pathological T * K combinations
	if (eff_r > 0 && nt > 0 && nc > 0)
	{
		const size_t vox = (size_t)(2 * eff_r + 1) * (size_t)(2 * eff_r + 1) * (size_t)(eff_r + 1);
		const size_t bytes_per_core = vox * (sizeof(Complex) + sizeof(RFLOAT));
		const size_t max_core_bytes = 512ULL * 1024ULL * 1024ULL;
		if ((size_t)nt * (size_t)nc * bytes_per_core > max_core_bytes)
			eff_r = 0;
	}

	n_threads = nt;
	r_core = eff_r;
	thread_cores.resize((size_t)nt);
	for (int t = 0; t < nt; t++)
	{
		thread_cores[t].resize((size_t)nc);
		for (int c = 0; c < nc; c++)
			thread_cores[t][c].configure(eff_r);
	}
}

void BPrefHybridContext::mergeAllCores(std::vector<BackProjector> &BPrefs)
{
	if (r_core <= 0 || n_classes <= 0 || n_threads <= 0)
		return;
	const int nc = std::min(n_classes, (int)BPrefs.size());
	const bool use_omp = (nc > 1 && n_threads > 1)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	// Parallel across independent classes; deterministic thread order 0..T-1 within each class
	#pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(nc, n_threads)) if(use_omp)
	for (int c = 0; c < nc; c++)
	{
		for (int t = 0; t < n_threads; t++)
		{
			if (thread_cores[t][c].touched)
			{
				thread_cores[t][c].mergeInto(BPrefs[c]);
				thread_cores[t][c].resetIfTouched();
			}
		}
	}
}

void BPrefHybridContext::clear()
{
	thread_cores.clear();
	slab_locks.reset();
	n_threads = 0;
	n_classes = 0;
	r_core = 0;
}

namespace
{
struct BpShellEntry
{
	int64_t base;
	int s0;
	int s1;
	RFLOAT dd000, dd001, dd010, dd011, dd100, dd101, dd110, dd111;
	RFLOAT val_r;
	RFLOAT val_i;
	RFLOAT base_wt;
};

static constexpr int BP_SHELL_TILE = 64;

inline void scatterCoreEntry(
		BPrefCoreBuffer &core,
		int cx, int cy, int cz,
		RFLOAT dd000, RFLOAT dd001, RFLOAT dd010, RFLOAT dd011,
		RFLOAT dd100, RFLOAT dd101, RFLOAT dd110, RFLOAT dd111,
		RFLOAT vr, RFLOAT vi, RFLOAT mw)
{
	if (!core.touched)
		core.ensureAllocated();
	const int dx = core.dim_x;
	const int dyx = core.yxdim;
	const int64_t b00 = (int64_t)cz * dyx + (int64_t)cy * dx + cx;
	const int64_t b01 = b00 + dx;
	const int64_t b10 = b00 + dyx;
	const int64_t b11 = b10 + dx;

	Complex * __restrict__ d = core.data.data();
	RFLOAT * __restrict__ w = core.weight.data();

	d[b00    ].real += dd000 * vr; d[b00    ].imag += dd000 * vi;
	d[b00 + 1].real += dd001 * vr; d[b00 + 1].imag += dd001 * vi;
	d[b01    ].real += dd010 * vr; d[b01    ].imag += dd010 * vi;
	d[b01 + 1].real += dd011 * vr; d[b01 + 1].imag += dd011 * vi;
	d[b10    ].real += dd100 * vr; d[b10    ].imag += dd100 * vi;
	d[b10 + 1].real += dd101 * vr; d[b10 + 1].imag += dd101 * vi;
	d[b11    ].real += dd110 * vr; d[b11    ].imag += dd110 * vi;
	d[b11 + 1].real += dd111 * vr; d[b11 + 1].imag += dd111 * vi;

	w[b00    ] += dd000 * mw; w[b00 + 1] += dd001 * mw;
	w[b01    ] += dd010 * mw; w[b01 + 1] += dd011 * mw;
	w[b10    ] += dd100 * mw; w[b10 + 1] += dd101 * mw;
	w[b11    ] += dd110 * mw; w[b11 + 1] += dd111 * mw;
}

inline void flushShellTile(
		const BpShellEntry *tile,
		int cnt,
		std::vector<BackProjector> &BPrefs,
		const int *class_ids,
		const RFLOAT *class_weights,
		int n_sig,
		BPrefHybridContext *hybrid_ctx)
{
	if (cnt <= 0)
		return;

	for (int s = 0; s < n_sig; s++)
	{
		const int cls = class_ids[s];
		const RFLOAT cw = class_weights[s];
		if (cw <= (RFLOAT)0.)
			continue;

		BackProjector &bp = BPrefs[cls];
		Complex * __restrict__ d = MULTIDIM_ARRAY(bp.data);
		RFLOAT * __restrict__ w = MULTIDIM_ARRAY(bp.weight);
		const int64_t dx = (int64_t)bp.data.xdim;
		const int64_t dyx = (int64_t)bp.data.yxdim;

		BPrefZSlabLock *locks = (hybrid_ctx != nullptr && hybrid_ctx->slab_locks)
			? hybrid_ctx->classLocks(cls) : nullptr;

		int held_s0 = -1, held_s1 = -1;
#ifdef _OPENMP
		auto unlock_held = [&]() {
			if (locks != nullptr && held_s0 >= 0)
			{
				if (held_s1 > held_s0)
					omp_unset_lock(&locks[held_s1].lock);
				omp_unset_lock(&locks[held_s0].lock);
				held_s0 = held_s1 = -1;
			}
		};
#endif

		for (int t = 0; t < cnt; t++)
		{
			const BpShellEntry &e = tile[t];
			const RFLOAT mw = cw * e.base_wt;
			if (mw <= (RFLOAT)0.)
				continue;
			const RFLOAT vr = cw * e.val_r;
			const RFLOAT vi = cw * e.val_i;

#ifdef _OPENMP
			if (locks != nullptr && (e.s0 != held_s0 || e.s1 != held_s1))
			{
				unlock_held();
				omp_set_lock(&locks[e.s0].lock);
				if (e.s1 > e.s0)
					omp_set_lock(&locks[e.s1].lock);
				held_s0 = e.s0;
				held_s1 = e.s1;
			}
#endif
			const int64_t b00 = e.base;
			const int64_t b01 = b00 + dx;
			const int64_t b10 = b00 + dyx;
			const int64_t b11 = b10 + dx;

			d[b00    ].real += e.dd000 * vr; d[b00    ].imag += e.dd000 * vi;
			d[b00 + 1].real += e.dd001 * vr; d[b00 + 1].imag += e.dd001 * vi;
			d[b01    ].real += e.dd010 * vr; d[b01    ].imag += e.dd010 * vi;
			d[b01 + 1].real += e.dd011 * vr; d[b01 + 1].imag += e.dd011 * vi;
			d[b10    ].real += e.dd100 * vr; d[b10    ].imag += e.dd100 * vi;
			d[b10 + 1].real += e.dd101 * vr; d[b10 + 1].imag += e.dd101 * vi;
			d[b11    ].real += e.dd110 * vr; d[b11    ].imag += e.dd110 * vi;
			d[b11 + 1].real += e.dd111 * vr; d[b11 + 1].imag += e.dd111 * vi;

			w[b00    ] += e.dd000 * mw; w[b00 + 1] += e.dd001 * mw;
			w[b01    ] += e.dd010 * mw; w[b01 + 1] += e.dd011 * mw;
			w[b10    ] += e.dd100 * mw; w[b10 + 1] += e.dd101 * mw;
			w[b11    ] += e.dd110 * mw; w[b11 + 1] += e.dd111 * mw;
		}
#ifdef _OPENMP
		unlock_held();
#endif
	}
}
} // anonymous namespace

bool BackProjector::backprojectorsShareGeometry3D(
		const std::vector<BackProjector> &BPrefs,
		const int *class_ids,
		int n_sig)
{
	if (n_sig <= 0 || class_ids == nullptr)
		return false;
	const int c0 = class_ids[0];
	if (c0 < 0 || c0 >= (int)BPrefs.size())
		return false;
	const BackProjector &b0 = BPrefs[c0];
	if (b0.ref_dim != 3 || b0.interpolator != TRILINEAR || b0.data.data == NULL || b0.weight.data == NULL)
		return false;
	for (int s = 1; s < n_sig; s++)
	{
		const int cs = class_ids[s];
		if (cs < 0 || cs >= (int)BPrefs.size())
			return false;
		const BackProjector &bs = BPrefs[cs];
		if (bs.ref_dim != 3 || bs.interpolator != TRILINEAR || bs.data.data == NULL || bs.weight.data == NULL)
			return false;
		if (bs.r_max != b0.r_max || bs.padding_factor != b0.padding_factor ||
		    STARTINGX(bs.data) != STARTINGX(b0.data) ||
		    STARTINGY(bs.data) != STARTINGY(b0.data) ||
		    STARTINGZ(bs.data) != STARTINGZ(b0.data) ||
		    bs.data.xdim != b0.data.xdim || bs.data.ydim != b0.data.ydim || bs.data.zdim != b0.data.zdim)
			return false;
	}
	return true;
}

void BackProjector::backprojectMultiClass(
		std::vector<BackProjector> &BPrefs,
		const int *class_ids,
		const RFLOAT *class_weights,
		int n_sig,
		const MultidimArray<Complex > &fimg_in,
		const Matrix2D<RFLOAT> &A,
		const RFLOAT *fctf_p,
		RFLOAT myscale,
		const RFLOAT *minvsigma2_p,
		bool ctf_premultiplied,
		BPrefHybridContext *hybrid_ctx,
		int thread_id)
{
	if (n_sig <= 0)
		return;

	const BackProjector &b0 = BPrefs[class_ids[0]];
	RFLOAT a[9];
	cpu_sa::computeScaledAinv3x3(A, (RFLOAT)b0.padding_factor, a);
	const RFLOAT a00 = a[0], a01 = a[1];
	const RFLOAT a10 = a[3], a11 = a[4];
	const RFLOAT a20 = a[6], a21 = a[7];

	const int max_r2 = ROUND(b0.r_max * b0.padding_factor) * ROUND(b0.r_max * b0.padding_factor);

	const RFLOAT AtA_xx = a00 * a00 + a10 * a10 + a20 * a20;
	const RFLOAT AtA_xy = a00 * a01 + a10 * a11 + a20 * a21;
	const RFLOAT AtA_yy = a01 * a01 + a11 * a11 + a21 * a21;
	const RFLOAT AtA_xy2 = AtA_xy * AtA_xy;

	const int s_dim = (int)YSIZE(fimg_in);
	const int sh = (int)XSIZE(fimg_in);
	const Complex * __restrict__ fimg_p = MULTIDIM_ARRAY(fimg_in);

	const int start_y = STARTINGY(b0.data);
	const int start_z = STARTINGZ(b0.data);
	const int mdlX = (int)b0.data.xdim;
	const int mdlY = (int)b0.data.ydim;
	const int mdlZ = (int)b0.data.zdim;
	const int64_t dx = (int64_t)mdlX;
	const int64_t dyx = (int64_t)b0.data.yxdim;

	const bool use_core = (hybrid_ctx != nullptr && hybrid_ctx->r_core > 0 &&
	                       thread_id >= 0 && thread_id < hybrid_ctx->n_threads);
	const int core_r = use_core ? hybrid_ctx->r_core : 0;

	BpShellEntry shell_tile[BP_SHELL_TILE];
	int shell_cnt = 0;

	for (int i = 0; i < s_dim; i++)
	{
		const int y = (i < sh) ? i : (i - s_dim);
		const int first_allowed_x = (i < sh) ? 0 : 1;

		const RFLOAT discr = AtA_xy2 * (RFLOAT)y * (RFLOAT)y - AtA_xx * (AtA_yy * (RFLOAT)y * (RFLOAT)y - (RFLOAT)max_r2);
		if (discr < (RFLOAT)0.0)
			continue;

		const RFLOAT d_ell = sqrt(discr) / AtA_xx;
		const RFLOAT q_ell = -AtA_xy * (RFLOAT)y / AtA_xx;
		int first_x = CEIL(q_ell - d_ell);
		int last_x = FLOOR(q_ell + d_ell);
		if (first_x < first_allowed_x) first_x = first_allowed_x;
		if (last_x > sh - 1) last_x = sh - 1;

		const RFLOAT xp_y = a01 * (RFLOAT)y;
		const RFLOAT yp_y = a11 * (RFLOAT)y;
		const RFLOAT zp_y = a21 * (RFLOAT)y;
		const int64_t row_off = (int64_t)i * (int64_t)sh;

		for (int x = first_x; x <= last_x; x++)
		{
			const int64_t idx = row_off + x;
			const RFLOAT inv_s2 = (minvsigma2_p != nullptr) ? minvsigma2_p[idx] : (RFLOAT)1.0;
			const RFLOAT myctf = ((fctf_p != nullptr) ? fctf_p[idx] : (RFLOAT)1.0) * myscale;

			RFLOAT base_val_scale, base_wt;
			if (ctf_premultiplied)
			{
				base_val_scale = inv_s2;
				base_wt = inv_s2 * myctf;
			}
			else
			{
				base_val_scale = myctf * inv_s2;
				base_wt = base_val_scale * myctf;
			}
			if (base_wt <= (RFLOAT)0.)
				continue;

			RFLOAT xp = a00 * (RFLOAT)x + xp_y;
			RFLOAT yp = a10 * (RFLOAT)x + yp_y;
			RFLOAT zp = a20 * (RFLOAT)x + zp_y;

			const double r2_3D = (double)xp * (double)xp + (double)yp * (double)yp + (double)zp * (double)zp;
			if (r2_3D > (double)max_r2)
				continue;

			const bool is_neg_x = (xp < (RFLOAT)0.);
			if (is_neg_x)
			{
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}

			const int x0 = FLOOR(xp);
			const RFLOAT fx = xp - (RFLOAT)x0;
			const int y0_log = FLOOR(yp);
			const RFLOAT fy = yp - (RFLOAT)y0_log;
			const int y0 = y0_log - start_y;
			const int z0_log = FLOOR(zp);
			const RFLOAT fz = zp - (RFLOAT)z0_log;
			const int z0 = z0_log - start_z;

			if (x0 < 0 || x0 + 1 >= mdlX || y0 < 0 || y0 + 1 >= mdlY || z0 < 0 || z0 + 1 >= mdlZ)
				continue;

			const RFLOAT mfx = (RFLOAT)1. - fx;
			const RFLOAT mfy = (RFLOAT)1. - fy;
			const RFLOAT mfz = (RFLOAT)1. - fz;

			const RFLOAT dd000 = mfz * mfy * mfx;
			const RFLOAT dd001 = mfz * mfy *  fx;
			const RFLOAT dd010 = mfz *  fy * mfx;
			const RFLOAT dd011 = mfz *  fy *  fx;
			const RFLOAT dd100 =  fz * mfy * mfx;
			const RFLOAT dd101 =  fz * mfy *  fx;
			const RFLOAT dd110 =  fz *  fy * mfx;
			const RFLOAT dd111 =  fz *  fy *  fx;

			const RFLOAT vr = fimg_p[idx].real * base_val_scale;
			const RFLOAT vi = is_neg_x ? -(fimg_p[idx].imag * base_val_scale) : (fimg_p[idx].imag * base_val_scale);

			if (use_core &&
			    (x0 + 1 <= core_r) &&
			    (y0_log >= -core_r) && (y0_log + 1 <= core_r) &&
			    (z0_log >= -core_r) && (z0_log + 1 <= core_r))
			{
				const int cx = x0;
				const int cy = y0_log + core_r;
				const int cz = z0_log + core_r;
				for (int s = 0; s < n_sig; s++)
				{
					const RFLOAT cw = class_weights[s];
					const RFLOAT mw = cw * base_wt;
					if (mw <= (RFLOAT)0.)
						continue;
					scatterCoreEntry(
						hybrid_ctx->thread_cores[thread_id][class_ids[s]],
						cx, cy, cz,
						dd000, dd001, dd010, dd011, dd100, dd101, dd110, dd111,
						cw * vr, cw * vi, mw);
				}
			}
			else
			{
				BpShellEntry &e = shell_tile[shell_cnt++];
				e.base = (int64_t)z0 * dyx + (int64_t)y0 * dx + (int64_t)x0;
				e.s0 = (int)(((int64_t)z0 * (int64_t)BPrefHybridContext::N_Z_SLABS) / (int64_t)mdlZ);
				e.s1 = (int)(((int64_t)(z0 + 1) * (int64_t)BPrefHybridContext::N_Z_SLABS) / (int64_t)mdlZ);
				e.dd000 = dd000; e.dd001 = dd001; e.dd010 = dd010; e.dd011 = dd011;
				e.dd100 = dd100; e.dd101 = dd101; e.dd110 = dd110; e.dd111 = dd111;
				e.val_r = vr;
				e.val_i = vi;
				e.base_wt = base_wt;

				if (shell_cnt == BP_SHELL_TILE)
				{
					flushShellTile(shell_tile, shell_cnt, BPrefs, class_ids, class_weights, n_sig, hybrid_ctx);
					shell_cnt = 0;
				}
			}
		}
	}

	if (shell_cnt > 0)
		flushShellTile(shell_tile, shell_cnt, BPrefs, class_ids, class_weights, n_sig, hybrid_ctx);
}

void BackProjector::backrotate3DMultiClass(
		std::vector<BackProjector> &BPrefs,
		const int *class_ids,
		const RFLOAT *class_weights,
		int n_sig,
		const MultidimArray<Complex > &fimg_in,
		const Matrix2D<RFLOAT> &A,
		const RFLOAT *fctf_p,
		RFLOAT myscale,
		const RFLOAT *minvsigma2_p,
		bool ctf_premultiplied,
		BPrefHybridContext *hybrid_ctx,
		int thread_id)
{
	if (n_sig <= 0)
		return;

	const BackProjector &b0 = BPrefs[class_ids[0]];
	RFLOAT a[9];
	cpu_sa::computeScaledAinv3x3(A, (RFLOAT)b0.padding_factor, a);
	const RFLOAT a00 = a[0], a01 = a[1], a02 = a[2];
	const RFLOAT a10 = a[3], a11 = a[4], a12 = a[5];
	const RFLOAT a20 = a[6], a21 = a[7], a22 = a[8];

	const int zdim = (int)ZSIZE(fimg_in);
	const int ydim = (int)YSIZE(fimg_in);
	const int xdim = (int)XSIZE(fimg_in);
	const int r_max_src = xdim - 1;
	const int r_max_src_2 = r_max_src * r_max_src;
	const int r_max_ref = (int)(b0.r_max * b0.padding_factor);
	const int r_max_ref_2 = r_max_ref * r_max_ref;

	const Complex * __restrict__ fimg_p = MULTIDIM_ARRAY(fimg_in);
	const int64_t f_yxdim = (int64_t)ydim * (int64_t)xdim;

	const int start_y = STARTINGY(b0.data);
	const int start_z = STARTINGZ(b0.data);
	const int mdlX = (int)b0.data.xdim;
	const int mdlY = (int)b0.data.ydim;
	const int mdlZ = (int)b0.data.zdim;
	const int64_t dx = (int64_t)mdlX;
	const int64_t dyx = (int64_t)b0.data.yxdim;

	const bool use_core = (hybrid_ctx != nullptr && hybrid_ctx->r_core > 0 &&
	                       thread_id >= 0 && thread_id < hybrid_ctx->n_threads);
	const int core_r = use_core ? hybrid_ctx->r_core : 0;

	BpShellEntry shell_tile[BP_SHELL_TILE];
	int shell_cnt = 0;

	for (int k = 0; k < zdim; k++)
	{
		const int z = (k <= r_max_src) ? k : (k - zdim);
		const int x_min = (k <= r_max_src) ? 0 : 1;
		const int z2 = z * z;
		const RFLOAT xp_z = a02 * (RFLOAT)z;
		const RFLOAT yp_z = a12 * (RFLOAT)z;
		const RFLOAT zp_z = a22 * (RFLOAT)z;
		const int64_t z_off = (int64_t)k * f_yxdim;

		for (int i = 0; i < ydim; i++)
		{
			const int y = (i <= r_max_src) ? i : (i - ydim);
			const int y2 = y * y;
			const RFLOAT yz2 = (RFLOAT)(y2 + z2);
			if (yz2 > (RFLOAT)r_max_src_2)
				continue;

			const int x_max = FLOOR(sqrt((RFLOAT)r_max_src_2 - yz2));
			const RFLOAT xp_yz = a01 * (RFLOAT)y + xp_z;
			const RFLOAT yp_yz = a11 * (RFLOAT)y + yp_z;
			const RFLOAT zp_yz = a21 * (RFLOAT)y + zp_z;
			const int64_t row_off = z_off + (int64_t)i * (int64_t)xdim;

			for (int x = x_min; x <= x_max; x++)
			{
				RFLOAT xp = a00 * (RFLOAT)x + xp_yz;
				RFLOAT yp = a10 * (RFLOAT)x + yp_yz;
				RFLOAT zp = a20 * (RFLOAT)x + zp_yz;

				// Stock BackProjector::backrotate3D truncates r_ref_2 to int
				const int r_ref_2 = (int)(xp * xp + yp * yp + zp * zp);
				if (r_ref_2 > r_max_ref_2)
					continue;

				const int64_t idx = row_off + x;
				const RFLOAT inv_s2 = (minvsigma2_p != nullptr) ? minvsigma2_p[idx] : (RFLOAT)1.0;
				const RFLOAT myctf = ((fctf_p != nullptr) ? fctf_p[idx] : (RFLOAT)1.0) * myscale;

				RFLOAT base_val_scale, base_wt;
				if (ctf_premultiplied)
				{
					base_val_scale = inv_s2;
					base_wt = inv_s2 * myctf;
				}
				else
				{
					base_val_scale = myctf * inv_s2;
					base_wt = base_val_scale * myctf;
				}
				if (base_wt <= (RFLOAT)0.)
					continue;

				const bool is_neg_x = (xp < (RFLOAT)0.);
				if (is_neg_x)
				{
					xp = -xp;
					yp = -yp;
					zp = -zp;
				}

				const int x0 = FLOOR(xp);
				const RFLOAT fx = xp - (RFLOAT)x0;
				const int y0_log = FLOOR(yp);
				const RFLOAT fy = yp - (RFLOAT)y0_log;
				const int y0 = y0_log - start_y;
				const int z0_log = FLOOR(zp);
				const RFLOAT fz = zp - (RFLOAT)z0_log;
				const int z0 = z0_log - start_z;

				if (x0 < 0 || x0 + 1 >= mdlX || y0 < 0 || y0 + 1 >= mdlY || z0 < 0 || z0 + 1 >= mdlZ)
					continue;

				const RFLOAT mfx = (RFLOAT)1. - fx;
				const RFLOAT mfy = (RFLOAT)1. - fy;
				const RFLOAT mfz = (RFLOAT)1. - fz;

				const RFLOAT dd000 = mfz * mfy * mfx;
				const RFLOAT dd001 = mfz * mfy *  fx;
				const RFLOAT dd010 = mfz *  fy * mfx;
				const RFLOAT dd011 = mfz *  fy *  fx;
				const RFLOAT dd100 =  fz * mfy * mfx;
				const RFLOAT dd101 =  fz * mfy *  fx;
				const RFLOAT dd110 =  fz *  fy * mfx;
				const RFLOAT dd111 =  fz *  fy *  fx;

				const RFLOAT vr = fimg_p[idx].real * base_val_scale;
				const RFLOAT vi = is_neg_x ? -(fimg_p[idx].imag * base_val_scale) : (fimg_p[idx].imag * base_val_scale);

				if (use_core &&
				    (x0 + 1 <= core_r) &&
				    (y0_log >= -core_r) && (y0_log + 1 <= core_r) &&
				    (z0_log >= -core_r) && (z0_log + 1 <= core_r))
				{
					const int cx = x0;
					const int cy = y0_log + core_r;
					const int cz = z0_log + core_r;
					for (int s = 0; s < n_sig; s++)
					{
						const RFLOAT cw = class_weights[s];
						const RFLOAT mw = cw * base_wt;
						if (mw <= (RFLOAT)0.)
							continue;
						scatterCoreEntry(
							hybrid_ctx->thread_cores[thread_id][class_ids[s]],
							cx, cy, cz,
							dd000, dd001, dd010, dd011, dd100, dd101, dd110, dd111,
							cw * vr, cw * vi, mw);
					}
				}
				else
				{
					BpShellEntry &e = shell_tile[shell_cnt++];
					e.base = (int64_t)z0 * dyx + (int64_t)y0 * dx + (int64_t)x0;
					e.s0 = (int)(((int64_t)z0 * (int64_t)BPrefHybridContext::N_Z_SLABS) / (int64_t)mdlZ);
					e.s1 = (int)(((int64_t)(z0 + 1) * (int64_t)BPrefHybridContext::N_Z_SLABS) / (int64_t)mdlZ);
					e.dd000 = dd000; e.dd001 = dd001; e.dd010 = dd010; e.dd011 = dd011;
					e.dd100 = dd100; e.dd101 = dd101; e.dd110 = dd110; e.dd111 = dd111;
					e.val_r = vr;
					e.val_i = vi;
					e.base_wt = base_wt;

					if (shell_cnt == BP_SHELL_TILE)
					{
						flushShellTile(shell_tile, shell_cnt, BPrefs, class_ids, class_weights, n_sig, hybrid_ctx);
						shell_cnt = 0;
					}
				}
			}
		}
	}

	if (shell_cnt > 0)
		flushShellTile(shell_tile, shell_cnt, BPrefs, class_ids, class_weights, n_sig, hybrid_ctx);
}

void BackProjector::getLowResDataAndWeight(MultidimArray<Complex > &lowres_data, MultidimArray<RFLOAT> &lowres_weight,
                                           int lowres_r_max)
{

	const int lowres_r2_max = ROUND(padding_factor * lowres_r_max) * ROUND(padding_factor * lowres_r_max);
	const int lowres_pad_size = 2 * (ROUND(padding_factor * lowres_r_max) + 1) + 1;

	// Check lowres_r_max is not too big
	if (lowres_r_max > r_max)
		REPORT_ERROR("BackProjector::getLowResDataAndWeight%%ERROR: lowres_r_max is bigger than r_max");

	// Initialize lowres_data and low_res_weight arrays
	lowres_data.clear();
	lowres_weight.clear();

	if (ref_dim == 2)
	{
		lowres_data.resize(lowres_pad_size, lowres_pad_size / 2 + 1);
		lowres_weight.resize(lowres_pad_size, lowres_pad_size / 2 + 1);
	}
	else
	{
		lowres_data.resize(lowres_pad_size, lowres_pad_size, lowres_pad_size / 2 + 1);
		lowres_weight.resize(lowres_pad_size, lowres_pad_size, lowres_pad_size / 2 + 1);
	}
	lowres_data.setXmippOrigin();
	lowres_data.xinit=0;
	lowres_weight.setXmippOrigin();
	lowres_weight.xinit=0;

	// fill lowres arrays with relevant values
	FOR_ALL_ELEMENTS_IN_ARRAY3D(lowres_data)
	{
		if (k*k + i*i + j*j <= lowres_r2_max)
		{
			A3D_ELEM(lowres_data, k, i, j) = A3D_ELEM(data, k , i, j);
			A3D_ELEM(lowres_weight, k, i, j) = A3D_ELEM(weight, k , i, j);
		}
	}
}

void BackProjector::setLowResDataAndWeight(MultidimArray<Complex > &lowres_data, MultidimArray<RFLOAT> &lowres_weight,
                                           int lowres_r_max)
{

	const int lowres_r2_max = ROUND(padding_factor * lowres_r_max) * ROUND(padding_factor * lowres_r_max);
	const int lowres_pad_size = 2 * (ROUND(padding_factor * lowres_r_max) + 1) + 1;

	// Check lowres_r_max is not too big
	if (lowres_r_max > r_max)
		REPORT_ERROR("BackProjector::getLowResDataAndWeight%%ERROR: lowres_r_max is bigger than r_max");

	// Check sizes of lowres_data and lowres_weight
	if (YSIZE(lowres_data) != lowres_pad_size || XSIZE(lowres_data) != lowres_pad_size / 2 + 1 ||
			(ref_dim ==3 && ZSIZE(lowres_data) != lowres_pad_size) )
		REPORT_ERROR("BackProjector::setLowResDataAndWeight%%ERROR: lowres_data is not of expected size...");
	if (YSIZE(lowres_weight) != lowres_pad_size || XSIZE(lowres_weight) != lowres_pad_size / 2 + 1 ||
			(ref_dim ==3 && ZSIZE(lowres_weight) != lowres_pad_size) )
		REPORT_ERROR("BackProjector::setLowResDataAndWeight%%ERROR: lowres_weight is not of expected size...");

	// Re-set origin to the expected place
	lowres_data.setXmippOrigin();
	lowres_data.xinit=0;
	lowres_weight.setXmippOrigin();
	lowres_weight.xinit=0;

	// Overwrite data and weight with the lowres arrays
	FOR_ALL_ELEMENTS_IN_ARRAY3D(lowres_data)
	{
		if (k*k + i*i + j*j <= lowres_r2_max)
		{
			A3D_ELEM(data, k, i, j) = A3D_ELEM(lowres_data, k , i, j);
			A3D_ELEM(weight, k, i, j) = A3D_ELEM(lowres_weight, k , i, j);
		}
	}
}

void BackProjector::getDownsampledAverage(MultidimArray<Complex>& avg, bool divide) const
{
	MultidimArray<RFLOAT> down_weight;

	// Pre-set down_data and down_weight sizes
	const int down_size = 2 * (r_max + 1) + 1;

	// Short side of data array
	switch (ref_dim)
	{
	case 2:
		avg.initZeros(down_size, down_size / 2 + 1);
		break;
	case 3:
		avg.initZeros(down_size, down_size, down_size / 2 + 1);
		break;
	default:
		REPORT_ERROR("BackProjector::getDownsampledAverage%%ERROR: Dimension of the data array should be 2 or 3");
	}
	// Set origin in the y.z-center, but on the left side for x.
	avg.setXmippOrigin();
	avg.xinit=0;
	// Resize down_weight the same as down_data
	down_weight.initZeros(avg);

	// Now calculate the down-sized sum (parallelized over output kp to avoid any write race)
	const RFLOAT inv_pad = (RFLOAT)1.0 / (RFLOAT)padding_factor;
	const long int dz0 = STARTINGZ(data), dz1 = FINISHINGZ(data);
	const long int dy0 = STARTINGY(data), dy1 = FINISHINGY(data);
	const long int dx0 = STARTINGX(data), dx1 = FINISHINGX(data);
	const long int az0 = STARTINGZ(avg),  az1 = FINISHINGZ(avg);

	// Precompute j -> jp and i -> ip lookup tables
	std::vector<int> jp_lut(dx1 - dx0 + 1);
	for (long int j = dx0; j <= dx1; j++)
		jp_lut[j - dx0] = ROUND((RFLOAT)j * inv_pad);
	std::vector<int> ip_lut(dy1 - dy0 + 1);
	for (long int i = dy0; i <= dy1; i++)
		ip_lut[i - dy0] = ROUND((RFLOAT)i * inv_pad);

	// Group input k indices by output kp
	std::vector<std::vector<long int>> kp_to_ks(az1 - az0 + 1);
	for (long int k = dz0; k <= dz1; k++)
	{
		int kp = ROUND((RFLOAT)k * inv_pad);
		kp_to_ks[kp - az0].push_back(k);
	}

	const bool use_omp = (ref_dim == 3 && NZYXSIZE(data) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int kp = az0; kp <= az1; kp++)
	{
		const std::vector<long int>& ks = kp_to_ks[kp - az0];
		for (size_t ki = 0; ki < ks.size(); ki++)
		{
			const long int k = ks[ki];
			for (long int i = dy0; i <= dy1; i++)
			{
				const int ip = ip_lut[i - dy0];
				const Complex* d_row = &A3D_ELEM(data, k, i, 0);
				const RFLOAT*  w_row = divide ? &A3D_ELEM(weight, k, i, 0) : NULL;
				Complex* a_row = &A3D_ELEM(avg, kp, ip, 0);
				RFLOAT* dw_row = &A3D_ELEM(down_weight, kp, ip, 0);
				for (long int j = dx0; j <= dx1; j++)
				{
					const int jp = jp_lut[j - dx0];
					a_row[jp] += d_row[j];
					dw_row[jp] += divide ? w_row[j] : (RFLOAT)1.0;
				}
			}
		}
	}

	// Calculate the straightforward average in the downsampled arrays
	const long int avg_sz = NZYXSIZE(avg);
	Complex* avg_p = MULTIDIM_ARRAY(avg);
	const RFLOAT* dw_p = MULTIDIM_ARRAY(down_weight);
	const bool use_omp_avg = (avg_sz > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) if(use_omp_avg)
	for (long int n = 0; n < avg_sz; n++)
	{
		if (dw_p[n] > 0.)
			avg_p[n] /= dw_p[n];
		else
			avg_p[n] = 0.;
	}
}

void BackProjector::calculateDownSampledFourierShellCorrelation(const MultidimArray<Complex>& avg1,
                                                                const MultidimArray<Complex>& avg2,
                                                                MultidimArray<RFLOAT>& fsc) const
{
	if (!avg1.sameShape(avg2))
		REPORT_ERROR("ERROR BackProjector::calculateDownSampledFourierShellCorrelation: two arrays have different sizes");

	MultidimArray<RFLOAT> num, den1, den2;
	num.initZeros(ori_size/2 + 1);
	den1.initZeros(num);
	den2.initZeros(num);
	fsc.initZeros(num);

	const int spec_sz = ori_size / 2 + 1;
	const long int az0 = STARTINGZ(avg1), az1 = FINISHINGZ(avg1);
	const long int ay0 = STARTINGY(avg1), ay1 = FINISHINGY(avg1);
	const long int ax0 = STARTINGX(avg1), ax1 = FINISHINGX(avg1);
	const long int rmax2 = (long int)r_max * (long int)r_max;
	const bool use_omp = (ZSIZE(avg1) > 1 && NZYXSIZE(avg1) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	const int nthr = use_omp ?
#ifdef _OPENMP
		omp_get_max_threads()
#else
		1
#endif
		: 1;
	std::vector<std::vector<RFLOAT>> t_num(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
	std::vector<std::vector<RFLOAT>> t_den1(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
	std::vector<std::vector<RFLOAT>> t_den2(nthr, std::vector<RFLOAT>(spec_sz, 0.0));

	#pragma omp parallel num_threads(nthr) if(use_omp)
	{
		const int tid =
#ifdef _OPENMP
			use_omp ? omp_get_thread_num() : 0;
#else
			0;
#endif
		RFLOAT* ln = t_num[tid].data();
		RFLOAT* ld1 = t_den1[tid].data();
		RFLOAT* ld2 = t_den2[tid].data();
		#pragma omp for schedule(dynamic, 2)
		for (long int k = az0; k <= az1; k++)
		{
			const long int k2 = k * k;
			if (k2 > rmax2) continue;
			for (long int i = ay0; i <= ay1; i++)
			{
				const long int ki2 = k2 + i * i;
				if (ki2 > rmax2) continue;
				const Complex* r1 = &A3D_ELEM(avg1, k, i, 0);
				const Complex* r2p = &A3D_ELEM(avg2, k, i, 0);
				for (long int j = ax0; j <= ax1; j++)
				{
					const long int r2 = ki2 + j * j;
					if (r2 > rmax2) continue;
					const int idx = ROUND(sqrt((RFLOAT)r2));
					const Complex& z1 = r1[j];
					const Complex& z2 = r2p[j];
					ln[idx]  += z1.real * z2.real + z1.imag * z2.imag;
					ld1[idx] += z1.norm();
					ld2[idx] += z2.norm();
				}
			}
		}
	}
	for (int t = 0; t < nthr; t++)
	{
		for (int s = 0; s < spec_sz; s++)
		{
			num(s)  += t_num[t][s];
			den1(s) += t_den1[t][s];
			den2(s) += t_den2[t][s];
		}
	}

	FOR_ALL_ELEMENTS_IN_ARRAY1D(fsc)
	{
		if (den1(i)*den2(i) > 0.)
		{
			fsc(i) = num(i)/sqrt(den1(i)*den2(i));
		}
	}

	// Always set zero-resolution shell to FSC=1
	// Raimond Ravelli reported a problem with FSC=1 at res=0 on 13feb2013...
	// (because of a suboptimal normalisation scheme, but anyway)
	fsc(0) = 1.;
}

void BackProjector::updateSSNRarrays(RFLOAT tau2_fudge,
                                     MultidimArray<RFLOAT> &tau2_io,
                                     MultidimArray<RFLOAT> &sigma2_out,
                                     MultidimArray<RFLOAT> &data_vs_prior_out,
                                     MultidimArray<RFLOAT> &fourier_coverage_out,
                                     const MultidimArray<RFLOAT>& fsc,
									 const MultidimArray<RFLOAT>& avgctf2,
                                     bool update_tau2_with_fsc,
                                     bool is_whole_instead_of_half,
									 bool correct_tau2_by_avgctf2)
{
	// never rely on references (handed to you from the outside) for computation:
	// they could be the same (i.e. reconstruct(..., dummy, dummy, dummy, dummy, ...); )
	MultidimArray<RFLOAT> sigma2, data_vs_prior, fourier_coverage;
	MultidimArray<RFLOAT> tau2 = tau2_io;
	MultidimArray<RFLOAT> counter;
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	RFLOAT oversampling_correction = (ref_dim == 3) ? (padding_factor * padding_factor * padding_factor) : (padding_factor * padding_factor);

	// First calculate the radial average of the (inverse of the) power of the noise in the reconstruction
	// This is the left-hand side term in the nominator of the Wiener-filter-like update formula
	// and it is stored inside the weight vector
	// Then, if (do_map) add the inverse of tau2-spectrum values to the weight
	const int spec_sz = ori_size / 2 + 1;
	const RFLOAT inv_pad = (RFLOAT)1.0 / (RFLOAT)padding_factor;
	const long int wz0 = STARTINGZ(weight), wz1 = FINISHINGZ(weight);
	const long int wy0 = STARTINGY(weight), wy1 = FINISHINGY(weight);
	const long int wx0 = STARTINGX(weight), wx1 = FINISHINGX(weight);
	const bool use_omp = (ref_dim == 3 && NZYXSIZE(weight) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	const int nthr = use_omp ?
#ifdef _OPENMP
		omp_get_max_threads()
#else
		1
#endif
		: 1;

	sigma2.initZeros(spec_sz);
	counter.initZeros(spec_sz);
	{
		std::vector<std::vector<RFLOAT>> t_sig(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		std::vector<std::vector<RFLOAT>> t_cnt(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		#pragma omp parallel num_threads(nthr) if(use_omp)
		{
			const int tid =
#ifdef _OPENMP
				use_omp ? omp_get_thread_num() : 0;
#else
				0;
#endif
			RFLOAT* ls = t_sig[tid].data();
			RFLOAT* lc = t_cnt[tid].data();
			#pragma omp for schedule(dynamic, 2)
			for (long int k = wz0; k <= wz1; k++)
			{
				const long int k2 = k * k;
				if (k2 >= max_r2) continue;
				for (long int i = wy0; i <= wy1; i++)
				{
					const long int ki2 = k2 + i * i;
					if (ki2 >= max_r2) continue;
					const RFLOAT* wrow = &A3D_ELEM(weight, k, i, 0);
					for (long int j = wx0; j <= wx1; j++)
					{
						const long int r2 = ki2 + j * j;
						if (r2 >= max_r2) continue;
						const int ires = ROUND(sqrt((RFLOAT)r2) * inv_pad);
						ls[ires] += oversampling_correction * wrow[j];
						lc[ires] += 1.;
					}
				}
			}
		}
		for (int t = 0; t < nthr; t++)
			for (int s = 0; s < spec_sz; s++)
			{
				DIRECT_A1D_ELEM(sigma2, s)  += t_sig[t][s];
				DIRECT_A1D_ELEM(counter, s) += t_cnt[t][s];
			}
	}

	// Average (inverse of) sigma2 in reconstruction
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(sigma2)
	{
		if (DIRECT_A1D_ELEM(sigma2, i) > 1e-20)
			DIRECT_A1D_ELEM(sigma2, i) = DIRECT_A1D_ELEM(counter, i) / DIRECT_A1D_ELEM(sigma2, i);
		else if (DIRECT_A1D_ELEM(sigma2, i) == 0)
			DIRECT_A1D_ELEM(sigma2, i) = 0.;
		else
		{
			std::cerr << " DIRECT_A1D_ELEM(sigma2, i)= " << DIRECT_A1D_ELEM(sigma2, i) << std::endl;
			REPORT_ERROR("BackProjector::reconstruct: ERROR: unexpectedly small, yet non-zero sigma2 value, this should not happen...");
		}
	}

	tau2.reshape(ori_size/2 + 1);
	data_vs_prior.initZeros(ori_size/2 + 1);
	fourier_coverage.initZeros(ori_size/2 + 1);
	counter.initZeros(ori_size/2 + 1);
	if (update_tau2_with_fsc)
	{
		// Then calculate new tau2 values, based on the FSC
		if (!fsc.sameShape(sigma2) || !fsc.sameShape(tau2))
		{
			fsc.printShape(std::cerr);
			tau2.printShape(std::cerr);
			sigma2.printShape(std::cerr);
			REPORT_ERROR("ERROR BackProjector::reconstruct: sigma2, tau2 and fsc have different sizes");
		}
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(sigma2)
		{
			// FSC cannot be negative or zero for conversion into tau2
			RFLOAT myfsc = XMIPP_MAX(0.001, DIRECT_A1D_ELEM(fsc, i));
			if (is_whole_instead_of_half)
			{
				// Factor two because of twice as many particles
				// Sqrt-term to get 60-degree phase errors....
				myfsc = sqrt(2. * myfsc / (myfsc + 1.));
			}
			myfsc = XMIPP_MIN(0.999, myfsc);
			RFLOAT myssnr = myfsc / (1. - myfsc);
			// Sjors 29nov2017 try tau2_fudge for pulling harder on Refine3D runs...
			myssnr *= tau2_fudge;
			RFLOAT fsc_based_tau = myssnr * DIRECT_A1D_ELEM(sigma2, i);
			DIRECT_A1D_ELEM(tau2, i) = fsc_based_tau;
			// data_vs_prior is merely for reporting: it is not used for anything in the reconstruction
			DIRECT_A1D_ELEM(data_vs_prior, i) = myssnr;
		}
	}

	// Validate tau2 spectrum and precompute invtau2 LUT BEFORE entering OpenMP parallel region
	std::vector<RFLOAT> invtau2_lut(spec_sz, 0.0);
	std::vector<char> tau2_is_zero(spec_sz, 0);
	const int max_ires_check = XMIPP_MIN(spec_sz - 1, r_max);
	for (int s = 0; s <= max_ires_check; s++)
	{
		const RFLOAT tv = DIRECT_A1D_ELEM(tau2, s);
		if (tv > 0.)
		{
			RFLOAT itv = 1. / (oversampling_correction * tau2_fudge * tv);
			if (correct_tau2_by_avgctf2 && DIRECT_A1D_ELEM(avgctf2, s) > 0.)
				itv *= 1. / DIRECT_A1D_ELEM(avgctf2, s);
			invtau2_lut[s] = itv;
		}
		else if (tv == 0.)
		{
			tau2_is_zero[s] = 1;
		}
		else
		{
			std::cerr << " sigma2= " << sigma2 << std::endl;
			std::cerr << " fsc= " << fsc << std::endl;
			std::cerr << " tau2= " << tau2 << std::endl;
			REPORT_ERROR("ERROR BackProjector::reconstruct: Negative or zero values encountered for tau2 spectrum!");
		}
	}

	// Now accumulate data_vs_prior if (!update_tau2_with_fsc)
	// Also accumulate fourier_coverage
	{
		std::vector<std::vector<RFLOAT>> t_dvp(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		std::vector<std::vector<RFLOAT>> t_cov(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		std::vector<std::vector<RFLOAT>> t_cnt(nthr, std::vector<RFLOAT>(spec_sz, 0.0));
		#pragma omp parallel num_threads(nthr) if(use_omp)
		{
			const int tid =
#ifdef _OPENMP
				use_omp ? omp_get_thread_num() : 0;
#else
				0;
#endif
			RFLOAT* ldvp = t_dvp[tid].data();
			RFLOAT* lcov = t_cov[tid].data();
			RFLOAT* lcnt = t_cnt[tid].data();
			#pragma omp for schedule(dynamic, 2)
			for (long int k = wz0; k <= wz1; k++)
			{
				const long int k2 = k * k;
				if (k2 >= max_r2) continue;
				for (long int i = wy0; i <= wy1; i++)
				{
					const long int ki2 = k2 + i * i;
					if (ki2 >= max_r2) continue;
					const RFLOAT* wrow = &A3D_ELEM(weight, k, i, 0);
					for (long int j = wx0; j <= wx1; j++)
					{
						const long int r2 = ki2 + j * j;
						if (r2 >= max_r2) continue;
						const int ires = ROUND(sqrt((RFLOAT)r2) * inv_pad);
						const RFLOAT invw = wrow[j];
						const RFLOAT invtau2 = tau2_is_zero[ires] ? (1. / (0.001 * invw)) : invtau2_lut[ires];
						const RFLOAT ratio = invw / invtau2;
						if (!update_tau2_with_fsc)
							ldvp[ires] += ratio;
						if (ratio >= 1.)
							lcov[ires] += 1.;
						lcnt[ires] += 1.;
					}
				}
			}
		}
		for (int t = 0; t < nthr; t++)
			for (int s = 0; s < spec_sz; s++)
			{
				if (!update_tau2_with_fsc)
					DIRECT_A1D_ELEM(data_vs_prior, s) += t_dvp[t][s];
				DIRECT_A1D_ELEM(fourier_coverage, s) += t_cov[t][s];
				DIRECT_A1D_ELEM(counter, s) += t_cnt[t][s];
			}
	}

	// Average data_vs_prior
	if (!update_tau2_with_fsc)
	{
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(data_vs_prior)
		{
			if (i > r_max)
				DIRECT_A1D_ELEM(data_vs_prior, i) = 0.;
			else if (DIRECT_A1D_ELEM(counter, i) < 0.001)
				DIRECT_A1D_ELEM(data_vs_prior, i) = 999.;
			else
				DIRECT_A1D_ELEM(data_vs_prior, i) /= DIRECT_A1D_ELEM(counter, i);
		}
	}

	// Calculate Fourier coverage in each shell
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fourier_coverage)
	{
		if (DIRECT_A1D_ELEM(counter, i) > 0.)
			DIRECT_A1D_ELEM(fourier_coverage, i) /= DIRECT_A1D_ELEM(counter, i);
	}

	// Send back the output
	tau2_io = tau2;
	sigma2_out = sigma2;
	data_vs_prior_out = data_vs_prior;
	fourier_coverage_out = fourier_coverage;
}

void BackProjector::externalReconstruct(MultidimArray<RFLOAT> &vol_out,
                                        FileName &fn_out,
                                        MultidimArray<RFLOAT> &fsc_halves_io,
                                        MultidimArray<RFLOAT> &tau2_io,
                                        MultidimArray<RFLOAT> &sigma2_ref,
                                        MultidimArray<RFLOAT> &data_vs_prior,
                                        RFLOAT pixel_size,
                                        RFLOAT particle_diameter,
                                        bool is_whole_instead_of_half,
                                        bool do_blush,
                                        std::string blush_args,
                                        RFLOAT tau2_fudge,
                                        int verb,
                                        std::string ext_gpu_spec)
{

	FileName fn_recons = fn_out+"_external_reconstruct.mrc";
	FileName fn_star = fn_out+"_external_reconstruct.star";
	FileName fn_out_star = fn_out+"_external_reconstruct_out.star";
	MultidimArray<RFLOAT> fsc_halves = fsc_halves_io;
	MultidimArray<RFLOAT> tau2 = tau2_io;

	// Fast path for Blush: persistent per-host daemon + compact /dev/shm float32 transfer
	// (Leaves non-Blush --external_reconstruct 100% untouched; falls back cleanly on tight /dev/shm or RELION_BLUSH_KEEP_FILES=1)
	if (do_blush && BlushDaemonClient::instance().isActive())
	{
		bool fatal_err = false;
		std::string daemon_err;
		if (BlushDaemonClient::instance().runCompactShm(
				data, weight, vol_out, fn_out, fsc_halves, tau2,
				ori_size, r_max, padding_factor, ref_dim,
				pixel_size, particle_diameter, tau2_fudge,
				blush_args, fatal_err, daemon_err))
		{
			return;
		}
		if (fatal_err)
		{
			REPORT_ERROR("ERROR: Blush daemon call failed: " + daemon_err);
		}
	}

	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	int padoridim = ROUND(padding_factor * ori_size);

	// Write out data array
	Image<Complex> Idata;
	if (ref_dim == 2) Idata().resize(pad_size, pad_size/2+1);
	else Idata().resize(pad_size, pad_size, pad_size/2+1);
	Projector::decenter(data, Idata(), max_r2);
	windowFourierTransform(Idata(), padoridim);
	ComplexIO::write(Idata(), fn_out+"_external_reconstruct_data", ".mrc");
	Idata.clear();

	// Write out weight array
	Image<RFLOAT> Iweight;
	if (ref_dim == 2) Iweight().resize(pad_size, pad_size/2+1);
	else Iweight().resize(pad_size, pad_size, pad_size/2+1);
	Projector::decenter(weight, Iweight(), max_r2);
	windowFourierTransform(Iweight(), padoridim);
	Iweight.write(fn_out+"_external_reconstruct_weight.mrc");
	Iweight.clear();

	// Write out STAR file for input to external reconstruction program
	MetaDataTable MDlist, MDtau;

	MDlist.setName("external_reconstruct_general");
	MDlist.setIsList(true);
	MDlist.addObject();
	MDlist.setValue(EMDL_OPTIMISER_EXTERNAL_RECONS_DATA_REAL, fn_out+"_external_reconstruct_data_real.mrc");
	MDlist.setValue(EMDL_OPTIMISER_EXTERNAL_RECONS_DATA_IMAG, fn_out+"_external_reconstruct_data_imag.mrc");
	MDlist.setValue(EMDL_OPTIMISER_EXTERNAL_RECONS_WEIGHT, fn_out+"_external_reconstruct_weight.mrc");
	MDlist.setValue(EMDL_OPTIMISER_EXTERNAL_RECONS_RESULT, fn_recons);
	MDlist.setValue(EMDL_OPTIMISER_EXTERNAL_RECONS_NEWSTAR, fn_out_star);
	MDlist.setValue(EMDL_MLMODEL_TAU2_FUDGE_FACTOR, tau2_fudge);
	MDlist.setValue(EMDL_MLMODEL_PADDING_FACTOR, padding_factor);
	MDlist.setValue(EMDL_MLMODEL_DIMENSIONALITY, ref_dim);
	MDlist.setValue(EMDL_MLMODEL_ORIGINAL_SIZE, ori_size);
	MDlist.setValue(EMDL_MLMODEL_CURRENT_SIZE, 2*r_max);
	MDlist.setValue(EMDL_MLMODEL_PIXEL_SIZE, pixel_size);
	MDlist.setValue(EMDL_OPTIMISER_PARTICLE_DIAMETER, particle_diameter);

	MDtau.setName("external_reconstruct_tau2");
	for (int ii = 0; ii < XSIZE(tau2); ii++)
	{
		MDtau.addObject();
		MDtau.setValue(EMDL_SPECTRAL_IDX, ii);
		MDtau.setValue(EMDL_MLMODEL_TAU2_REF, tau2(ii));
		MDtau.setValue(EMDL_MLMODEL_FSC_HALVES_REF, fsc_halves(ii));
	}

	std::ofstream  fh;
	fh.open((fn_star).c_str(), std::ios::out);
	if (!fh) REPORT_ERROR( (std::string)"BackProjector::externalReconstruct: Cannot write file: " + fn_star);
	MDlist.write(fh);
	MDtau.write(fh);
	fh.close();

	bool vol_out_loaded_from_shm = false;
	if (do_blush)
	{
		if (BlushDaemonClient::instance().isActive())
		{
			std::string daemon_err;
			if (!BlushDaemonClient::instance().runStarFileWithShmOut(
					fn_star, blush_args, ori_size, ref_dim, vol_out, vol_out_loaded_from_shm, daemon_err))
			{
				REPORT_ERROR("ERROR: Blush daemon call failed for " + std::string(fn_star) + ": " + daemon_err);
			}
		}
		else
		{
			//run python wrapper command
			std::string cmd = "relion_python_blush " + fn_star;

			cmd += " " + blush_args;

			// The typical command will look something like this:
			// relion_python_blush Refine3D/job024/run_it006_half2_class001_external_reconstruct.star  -m v1.0 --gpu 1
        
			FILE* pipe = popen(cmd.c_str(), "r");
			if (!pipe)
				throw std::runtime_error("Failed to dispatch command: " + cmd);

			char buffer[128];
			std::string result;

			// read till end of process
			while (!feof(pipe))
				if (fgets(buffer, 128, pipe) != nullptr)
					result += buffer;

			pclose(pipe);

			if (trim2(result) != "success")
			{
				std::cerr << std::endl << "Something went wrong in the external Python call..." << std::endl;
				std::cerr << "Command: " << cmd << std::endl;
				std::cerr << result << std::endl;
				exit(1);
			}
		}
	}
	else
	{
		// Make the system call: program name plus the STAR file for the external reconstruction program as its first argument
		char *my_exec = getenv("RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE");
		char default_exec[] = DEFAULT_EXTERNAL_RECONSTRUCT;
		if (my_exec == NULL)
			my_exec = default_exec;
		std::string command = std::string(my_exec) + " " + fn_star;
		// Auto-forward active --gpu device IDs to SIDESPLITTER_GPU when unset (CLI convenience, thread-safe prefix).
		// Set RELION_SIDESPLITTER_AUTO_GPU=0 to disable, or set SIDESPLITTER_GPU explicitly (e.g. SIDESPLITTER_GPU=none).
		const char *auto_gpu_env = getenv("RELION_SIDESPLITTER_AUTO_GPU");
		const bool allow_auto_gpu = (auto_gpu_env == NULL || auto_gpu_env[0] == '\0' || std::atoi(auto_gpu_env) != 0);
		if (allow_auto_gpu && !ext_gpu_spec.empty() && getenv("SIDESPLITTER_GPU") == NULL)
		{
			bool safe_spec = (ext_gpu_spec.front() >= '0' && ext_gpu_spec.front() <= '9' &&
			                  ext_gpu_spec.back() >= '0' && ext_gpu_spec.back() <= '9');
			for (size_t si = 0; safe_spec && si < ext_gpu_spec.size(); si++)
			{
				const char ch = ext_gpu_spec[si];
				if (!((ch >= '0' && ch <= '9') || ch == ':' || ch == ','))
					safe_spec = false;
			}
			if (safe_spec)
				command = "SIDESPLITTER_GPU=" + ext_gpu_spec + " " + command;
		}
		if (verb > 0)
			std::cout << std::endl << " + Making system call for external reconstruction: " << command << std::endl;
		int res = system(command.c_str());
		if (res) REPORT_ERROR(" ERROR: there was something wrong with system call: " + command);
		else if (verb > 0)
			std::cout << " + External reconstruction finished successfully, reading result back in ... " << std::endl;
	}

	// Read the resulting map back into memory (unless already read from /dev/shm)
	if (!vol_out_loaded_from_shm)
	{
		Iweight.read(fn_recons);
		vol_out = Iweight();
		vol_out.setXmippOrigin();
	}

	if (exists(fn_out_star))
	{
		MetaDataTable MDnewtau;
		MDnewtau.read(fn_out_star);
		if (!MDnewtau.containsLabel(EMDL_SPECTRAL_IDX))
			REPORT_ERROR("ERROR: external reconstruct output STAR file does not contain spectral idx!");

		// Directly update tau2 spectrum
		int idx;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDnewtau)
		{
			MDnewtau.getValue(EMDL_SPECTRAL_IDX, idx);
			if (idx >= XSIZE(tau2_io)) continue;
			if (MDnewtau.containsLabel(EMDL_MLMODEL_TAU2_REF))
			{
				MDnewtau.getValue(EMDL_MLMODEL_TAU2_REF, tau2_io(idx));
				data_vs_prior(idx) = tau2_io(idx) / sigma2_ref(idx);
			}
			else if (MDnewtau.containsLabel(EMDL_POSTPROCESS_FSC_GENERAL))
			{
				MDnewtau.getValue(EMDL_SPECTRAL_IDX, idx);
				MDnewtau.getValue(EMDL_POSTPROCESS_FSC_GENERAL, fsc_halves_io(idx));

				RFLOAT myfsc = XMIPP_MAX(0.001, fsc_halves_io(idx));
				if (is_whole_instead_of_half)
				{
					// Factor two because of twice as many particles
					// Sqrt-term to get 60-degree phase errors....
					myfsc = sqrt(2. * myfsc / (myfsc + 1.));
				}
				myfsc = XMIPP_MIN(0.999, myfsc);
				RFLOAT myssnr = myfsc / (1. - myfsc);
				myssnr *= tau2_fudge;
				tau2_io(idx) = myssnr * sigma2_ref(idx);
				data_vs_prior(idx) = myssnr;
			}
			else
			{
				REPORT_ERROR("ERROR: output STAR file from external reconstruct does not contain tau2 or FSC array");
			}
		}
		if (verb > 0) std::cout << " + External reconstruction successfully updated external tau2 array ... " << std::endl;
	}

}

void BackProjector::reconstruct(MultidimArray<RFLOAT> &vol_out,
                                int max_iter_preweight,
                                bool do_map,
                                const MultidimArray<RFLOAT> &tau2,
                                RFLOAT tau2_fudge,
                                RFLOAT normalise,
                                int minres_map,
                                bool printTimes,
                                Image<RFLOAT>* weight_out,
                                bool do_gpu,
                                int gpu_dev_id,
                                size_t min_free_gpu_bytes,
                                FourierTransformer *ext_transformer)
{
#ifdef TIMING
	Timer ReconTimer;
	int ReconS_1 = ReconTimer.setNew(" RcS1_Init ");
	int ReconS_2 = ReconTimer.setNew(" RcS2_Shape&Noise ");
	int ReconS_2_5 = ReconTimer.setNew(" RcS2.5_Regularize ");
	int ReconS_3 = ReconTimer.setNew(" RcS3_skipGridding ");
	int ReconS_4 = ReconTimer.setNew(" RcS4_doGridding_norm ");
	int ReconS_5 = ReconTimer.setNew(" RcS5_doGridding_init ");
	int ReconS_6 = ReconTimer.setNew(" RcS6_doGridding_iter ");
	int ReconS_7 = ReconTimer.setNew(" RcS7_doGridding_apply ");
	int ReconS_8 = ReconTimer.setNew(" RcS8_blobConvolute ");
	int ReconS_9 = ReconTimer.setNew(" RcS9_blobResize ");
	int ReconS_10 = ReconTimer.setNew(" RcS10_blobSetReal ");
	int ReconS_11 = ReconTimer.setNew(" RcS11_blobSetTemp ");
	int ReconS_12 = ReconTimer.setNew(" RcS12_blobTransform ");
	int ReconS_13 = ReconTimer.setNew(" RcS13_blobCenterFFT ");
	int ReconS_14 = ReconTimer.setNew(" RcS14_blobNorm1 ");
	int ReconS_15 = ReconTimer.setNew(" RcS15_blobSoftMask ");
	int ReconS_16 = ReconTimer.setNew(" RcS16_blobNorm2 ");
	int ReconS_17 = ReconTimer.setNew(" RcS17_WindowReal ");
	int ReconS_18 = ReconTimer.setNew(" RcS18_GriddingCorrect ");
	int ReconS_19 = ReconTimer.setNew(" RcS19_tauInit ");
	int ReconS_20 = ReconTimer.setNew(" RcS20_tausetReal ");
	int ReconS_21 = ReconTimer.setNew(" RcS21_tauTransform ");
	int ReconS_22 = ReconTimer.setNew(" RcS22_tautauRest ");
	int ReconS_23 = ReconTimer.setNew(" RcS23_tauShrinkToFit ");
	int ReconS_24 = ReconTimer.setNew(" RcS24_extra ");
#endif

	RCTIC(ReconTimer,ReconS_1);
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	RFLOAT oversampling_correction = (ref_dim == 3) ? (padding_factor * padding_factor * padding_factor) : (padding_factor * padding_factor);

//#define DEBUG_RECONSTRUCT
#ifdef DEBUG_RECONSTRUCT
	Image<RFLOAT> ttt;
	FileName fnttt;
	ttt()=weight;
	ttt.write("reconstruct_initial_weight.spi");
	std::cerr << " pad_size= " << pad_size << " padding_factor= " << padding_factor << " max_r2= " << max_r2 << std::endl;
    FourierTransformer transformer2;
    ttt().resize(vol_out);
    transformer2.setReal(ttt()); // Fake set real. 1. Allocate space for Fconv 2. calculate plans.
	MultidimArray<Complex>& Fconv2 = transformer2.getFourierReference();
    Fconv2.initZeros(); // to remove any stuff from the input volume
    Projector::decenter(data, Fconv2, max_r2);
    windowToOridimRealSpace(transformer2, ttt(), printTimes);
    ttt.write("reconstruct_initial_data.spi");
    std::cerr << "DEBUG_RECONSTRUCT: Written out reconstruct_initial_weight.spi and reconstruct_initial_data.spi" << std::endl;
#endif

	// Allocate Fconv directly without creating throwaway FFTW plans on dummy vol_out
	FourierTransformer local_transformer;
	FourierTransformer &transformer = (ext_transformer != NULL) ? *ext_transformer : local_transformer;
	MultidimArray<Complex>& Fconv = transformer.getFourierReference();
	if (ref_dim == 2)
		Fconv.reshape(1, pad_size, pad_size / 2 + 1);
	else
		Fconv.reshape(pad_size, pad_size, pad_size / 2 + 1);
	vol_out.clear();

	RCTOC(ReconTimer,ReconS_1);
	RCTIC(ReconTimer,ReconS_2);

	// Go from projector-centered to FFTW-uncentered
	MultidimArray<RFLOAT> Fweight;
	Fweight.reshape(Fconv);
	Projector::decenter(weight, Fweight, max_r2);

	const long int fzdim = ZSIZE(Fconv);
	const long int fydim = YSIZE(Fconv);
	const long int fxdim = XSIZE(Fconv);
	const RFLOAT inv_pad = (RFLOAT)1.0 / (RFLOAT)padding_factor;
	const bool use_omp = (ref_dim == 3 && NZYXSIZE(Fconv) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	RCTOC(ReconTimer,ReconS_2);
	RCTIC(ReconTimer,ReconS_2_5);
	// Apply MAP-additional term to the Fweight array
	// This will regularise the actual reconstruction
	if (do_map)
	{
		// Precompute invtau2 LUT and validate tau2 BEFORE OpenMP region (only up to r_max)
		const int tau_sz = XSIZE(tau2);
		const int max_s = XMIPP_MIN(tau_sz - 1, r_max);
		std::vector<RFLOAT> invtau2_lut(tau_sz, 0.0);
		std::vector<char> tau2_is_small(tau_sz, 0);
		for (int s = 0; s <= max_s; s++)
		{
			const RFLOAT tv = DIRECT_A1D_ELEM(tau2, s);
			if (tv > 0.)
				invtau2_lut[s] = 1. / (oversampling_correction * tau2_fudge * tv);
			else if (tv < 1e-20)
				tau2_is_small[s] = 1;
			else
			{
				std::cerr << " tau2= " << tau2 << std::endl;
				REPORT_ERROR("ERROR BackProjector::reconstruct: Negative or zero values encountered for tau2 spectrum!");
			}
		}

		// Then, add the inverse of tau2-spectrum values to the weight
		#pragma omp parallel for schedule(dynamic, 2) if(use_omp)
		for (long int k = 0; k < fzdim; k++)
		{
			const long int kp = (k < fxdim) ? k : (k - fzdim);
			const long int kp2 = kp * kp;
			if (kp2 >= max_r2) continue;
			for (long int i = 0; i < fydim; i++)
			{
				const long int ip = (i < fxdim) ? i : (i - fydim);
				const long int ki2 = kp2 + ip * ip;
				if (ki2 >= max_r2) continue;
				RFLOAT* fw_row = &DIRECT_A3D_ELEM(Fweight, k, i, 0);
				for (long int j = 0; j < fxdim; j++)
				{
					const long int r2 = ki2 + j * j;
					if (r2 >= max_r2) break;
					const int ires = ROUND(sqrt((RFLOAT)r2) * inv_pad);
					if (ires >= minres_map)
					{
						RFLOAT invw = fw_row[j];
						RFLOAT invtau2;
						if (tau2_is_small[ires])
							invtau2 = (invw > 1e-20) ? (1. / (0.001 * invw)) : 0.;
						else
							invtau2 = invtau2_lut[ires];
						fw_row[j] = invw + invtau2;
					}
				}
			}
		}
	} //end if do_map

	RCTOC(ReconTimer,ReconS_2_5);
	if (skip_gridding || max_iter_preweight <= 0)
	{
		RCTIC(ReconTimer,ReconS_3);
		Projector::decenter(data, Fconv, max_r2);

		// Prevent divisions by zero: set Fweight to at least 1/1000th of the radially averaged weight at that resolution
		// beyond r_max, set Fweight to at least 1/1000th of the radially averaged weight at r_max;
		MultidimArray<RFLOAT> radavg_weight(r_max), counter(r_max);
		const int round_max_r2 = ROUND(r_max * padding_factor * r_max * padding_factor);
		const int nthr = use_omp ?
#ifdef _OPENMP
			omp_get_max_threads()
#else
			1
#endif
			: 1;
		std::vector<std::vector<RFLOAT>> t_rad(nthr, std::vector<RFLOAT>(r_max, 0.0));
		std::vector<std::vector<RFLOAT>> t_cnt(nthr, std::vector<RFLOAT>(r_max, 0.0));
		std::atomic<bool> ires_oob(false);

		#pragma omp parallel num_threads(nthr) if(use_omp)
		{
			const int tid =
#ifdef _OPENMP
				use_omp ? omp_get_thread_num() : 0;
#else
				0;
#endif
			RFLOAT* lrad = t_rad[tid].data();
			RFLOAT* lcnt = t_cnt[tid].data();
			#pragma omp for schedule(dynamic, 2)
			for (long int k = 0; k < fzdim; k++)
			{
				const long int kp = (k < fxdim) ? k : (k - fzdim);
				const long int kp2 = kp * kp;
				if (kp2 >= round_max_r2) continue;
				for (long int i = 0; i < fydim; i++)
				{
					const long int ip = (i < fxdim) ? i : (i - fydim);
					const long int ki2 = kp2 + ip * ip;
					if (ki2 >= round_max_r2) continue;
					const RFLOAT* fw_row = &DIRECT_A3D_ELEM(Fweight, k, i, 0);
					for (long int j = 0; j < fxdim; j++)
					{
						const long int r2 = ki2 + j * j;
						if (r2 >= round_max_r2) break;
						const int ires = FLOOR(sqrt((RFLOAT)r2) * inv_pad);
						if (ires >= r_max)
						{
							ires_oob.store(true, std::memory_order_relaxed);
							continue;
						}
						lrad[ires] += fw_row[j];
						lcnt[ires] += 1.;
					}
				}
			}
		}
		if (ires_oob.load())
			REPORT_ERROR("BUG: ires >=XSIZE(radavg_weight) ");
		for (int t = 0; t < nthr; t++)
			for (int s = 0; s < r_max; s++)
			{
				DIRECT_A1D_ELEM(radavg_weight, s) += t_rad[t][s];
				DIRECT_A1D_ELEM(counter, s) += t_cnt[t][s];
			}

		// Calculate 1/1000th of radial averaged weight
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(radavg_weight)
		{
			if (DIRECT_A1D_ELEM(counter, i) > 0. || DIRECT_A1D_ELEM(radavg_weight, i) > 0.)
			{
				DIRECT_A1D_ELEM(radavg_weight, i) /= 1000.* DIRECT_A1D_ELEM(counter, i);
			}
			else
			{
				std::cerr << " counter= " << counter << std::endl;
				std::cerr << " radavg_weight= " << radavg_weight << std::endl;
				REPORT_ERROR("BUG: zeros in counter or radavg_weight!");
			}
		}

		std::atomic<bool> have_warned(false);
		const RFLOAT* rad_p = MULTIDIM_ARRAY(radavg_weight);
		// perform XMIPP_MAX on all weight elements inside max_r2 (outside max_r2, Fconv is 0 from decenter)
		#pragma omp parallel for schedule(dynamic, 2) if(use_omp)
		for (long int k = 0; k < fzdim; k++)
		{
			const long int kp = (k < fxdim) ? k : (k - fzdim);
			const long int kp2 = kp * kp;
			if (kp2 > max_r2) continue;
			for (long int i = 0; i < fydim; i++)
			{
				const long int ip = (i < fxdim) ? i : (i - fydim);
				const long int ki2 = kp2 + ip * ip;
				if (ki2 > max_r2) continue;
				const RFLOAT* fw_row = &DIRECT_A3D_ELEM(Fweight, k, i, 0);
				Complex* fc_row = &DIRECT_A3D_ELEM(Fconv, k, i, 0);
				for (long int j = 0; j < fxdim; j++)
				{
					const long int r2 = ki2 + j * j;
					if (r2 > max_r2) break;
					const int ires = FLOOR(sqrt((RFLOAT)r2) * inv_pad);
					const RFLOAT w = XMIPP_MAX(fw_row[j], rad_p[(ires < r_max) ? ires : (r_max - 1)]);
					if (w == 0.)
					{
						if (abs(fc_row[j]) > 0. && !have_warned.exchange(true))
						{
							#pragma omp critical(skip_gridding_warn)
							{
								std::cerr << " WARNING: ignoring divide by zero in skip_gridding: ires = " << ires << " kp = " << kp << " ip = " << ip << " jp = " << j << std::endl;
								std::cerr << " Fconv= " << fc_row[j] << " Fweight= " << fw_row[j] << " radavg_weight=" << rad_p[(ires < r_max) ? ires : (r_max - 1)] << std::endl;
								std::cerr << " max_r2 = " << max_r2 << " r_max = " << r_max << " padding_factor = " << padding_factor
								          << " ROUND(sqrt(max_r2)) = " << ROUND(sqrt(max_r2)) << " ROUND(r_max * padding_factor) = " << ROUND(r_max * padding_factor) << std::endl;
							}
						}
					}
					else
					{
						fc_row[j] /= w;
					}
				}
			}
		}
	}
	else
	{
		RCTIC(ReconTimer,ReconS_4);

		// Divide both data and Fweight by normalisation factor to prevent FFT's with very large values....
#ifdef DEBUG_RECONSTRUCT
		std::cerr << " normalise= " << normalise << std::endl;
#endif
		const RFLOAT inv_norm = (RFLOAT)1.0 / normalise;
		{
			const long int fwsz = NZYXSIZE(Fweight);
			RFLOAT* fwp = MULTIDIM_ARRAY(Fweight);
			#pragma omp parallel for schedule(static) if(use_omp)
			for (long int n = 0; n < fwsz; n++)
				fwp[n] *= inv_norm;

			const long int dsz = NZYXSIZE(data);
			Complex* dp = MULTIDIM_ARRAY(data);
			#pragma omp parallel for schedule(static) if(use_omp)
			for (long int n = 0; n < dsz; n++)
			{
				dp[n].real *= inv_norm;
				dp[n].imag *= inv_norm;
			}
		}

		RCTOC(ReconTimer,ReconS_4);
		RCTIC(ReconTimer,ReconS_5);

		// Fnewweight can become too large for a float: always keep this one in double-precision
		MultidimArray<double> Fnewweight;
		Fnewweight.reshape(Fconv);

		const int padhdim = pad_size / 2;
		const long int max_coord = std::max<long int>(padhdim, pad_size - padhdim);
		const long int max_r2_blob = (ref_dim == 3 ? 3L : 2L) * max_coord * max_coord;
		const RFLOAT normftblob = tab_ftblob(0.);
		const RFLOAT inv_normftblob = (RFLOAT)1.0 / normftblob;
		const RFLOAT inv_oripad = (RFLOAT)1.0 / (RFLOAT)(ori_size * padding_factor);
		std::vector<double> blob_lut(max_r2_blob + 1);
		#pragma omp parallel for schedule(static) if(max_r2_blob > 4096 && use_omp)
		for (long int r2 = 0; r2 <= max_r2_blob; r2++)
			blob_lut[r2] = static_cast<double>(tab_ftblob(sqrt((RFLOAT)r2) * inv_oripad) * inv_normftblob);

		const long int fcsz = NZYXSIZE(Fconv);

		bool preweight_done_on_gpu = false;
#if defined(_CUDA_ENABLED) && !defined(DEBUG_RECONSTRUCT)
		if (do_gpu && ref_dim == 3)
		{
			preweight_done_on_gpu = cudaReconstructPreweight3D(
				MULTIDIM_ARRAY(Fweight), pad_size, max_r2, max_iter_preweight,
				blob_lut.data(), blob_lut.size(),
				MULTIDIM_ARRAY(Fnewweight),
				gpu_dev_id, min_free_gpu_bytes);
		}
#endif

		if (!preweight_done_on_gpu)
		{
			// Initialise Fnewweight with 1's and 0's. (also see comments below)
			{
				const long int wz0 = STARTINGZ(weight), wz1 = FINISHINGZ(weight);
				const long int wy0 = STARTINGY(weight), wy1 = FINISHINGY(weight);
				const long int wx0 = STARTINGX(weight), wx1 = FINISHINGX(weight);
				#pragma omp parallel for schedule(static) if(use_omp)
				for (long int k = wz0; k <= wz1; k++)
				{
					const long int k2 = k * k;
					for (long int i = wy0; i <= wy1; i++)
					{
						const long int ki2 = k2 + i * i;
						RFLOAT* wrow = &A3D_ELEM(weight, k, i, 0);
						for (long int j = wx0; j <= wx1; j++)
							wrow[j] = (ki2 + j * j < max_r2) ? (RFLOAT)1. : (RFLOAT)0.;
					}
				}
			}
			decenter(weight, Fnewweight, max_r2);

			// Allocate Mconv and reuse FFTW plans across all max_iter_preweight iterations
			MultidimArray<RFLOAT> Mconv;
			if (ref_dim == 2)
				Mconv.reshape(pad_size, pad_size);
			else
				Mconv.reshape(pad_size, pad_size, pad_size);
			transformer.setReal(Mconv);

			const long int mz = ZSIZE(Mconv), my = YSIZE(Mconv), mx = XSIZE(Mconv);

			RCTOC(ReconTimer,ReconS_5);
			// Iterative algorithm as in  Eq. [14] in Pipe & Menon (1999)
			// or Eq. (4) in Matej (2001)
			for (int iter = 0; iter < max_iter_preweight; iter++)
			{
				RCTIC(ReconTimer,ReconS_6);
				{
					Complex* fcp = MULTIDIM_ARRAY(Fconv);
					const double* fnwp = MULTIDIM_ARRAY(Fnewweight);
					const RFLOAT* fwp = MULTIDIM_ARRAY(Fweight);
					#pragma omp parallel for schedule(static) if(use_omp)
					for (long int n = 0; n < fcsz; n++)
						fcp[n] = Complex((RFLOAT)(fnwp[n] * (double)fwp[n]), (RFLOAT)0.0);
				}

				// Convolute through Fourier-transform reusing Mconv & FFTW plans
				transformer.inverseFourierTransform();
				#pragma omp parallel for schedule(static) if(use_omp)
				for (long int k = 0; k < mz; k++)
				{
					const long int kp = (k < padhdim) ? k : (k - pad_size);
					const long int kp2 = kp * kp;
					for (long int i = 0; i < my; i++)
					{
						const long int ip = (i < padhdim) ? i : (i - pad_size);
						const long int ki2 = kp2 + ip * ip;
						RFLOAT* mrow = &DIRECT_A3D_ELEM(Mconv, k, i, 0);
						for (long int j = 0; j < mx; j++)
						{
							const long int jp = (j < padhdim) ? j : (j - pad_size);
							mrow[j] *= static_cast<RFLOAT>(blob_lut[ki2 + jp * jp]);
						}
					}
				}
				transformer.FourierTransform();

#ifdef DEBUG_RECONSTRUCT
				RFLOAT corr_min = LARGE_NUMBER, corr_max = -LARGE_NUMBER, corr_avg = 0., corr_nn = 0.;
#endif
#ifdef DEBUG_RECONSTRUCT
				#pragma omp parallel for schedule(dynamic, 2) reduction(min:corr_min) reduction(max:corr_max) reduction(+:corr_avg, corr_nn) if(use_omp)
#else
				#pragma omp parallel for schedule(dynamic, 2) if(use_omp)
#endif
				for (long int k = 0; k < fzdim; k++)
				{
					const long int kp = (k < fxdim) ? k : (k - fzdim);
					const long int kp2 = kp * kp;
					if (kp2 >= max_r2) continue;
					for (long int i = 0; i < fydim; i++)
					{
						const long int ip = (i < fxdim) ? i : (i - fydim);
						const long int ki2 = kp2 + ip * ip;
						if (ki2 >= max_r2) continue;
						const Complex* fc_row = &DIRECT_A3D_ELEM(Fconv, k, i, 0);
						double* fnw_row = &DIRECT_A3D_ELEM(Fnewweight, k, i, 0);
						for (long int j = 0; j < fxdim; j++)
						{
							if (ki2 + j * j >= max_r2) break;
							const RFLOAT w = XMIPP_MAX((RFLOAT)1e-6, abs(fc_row[j]));
							fnw_row[j] /= w;
#ifdef DEBUG_RECONSTRUCT
							corr_avg += w;
							corr_nn += 1.;
							if (w < corr_min) corr_min = w;
							if (w > corr_max) corr_max = w;
#endif
						}
					}
				}

				RCTOC(ReconTimer,ReconS_6);

#ifdef DEBUG_RECONSTRUCT
				std::cerr << " PREWEIGHTING ITERATION: "<< iter + 1 << " OF " << max_iter_preweight << std::endl;
				// report of maximum and minimum values of current conv_weight
				std::cerr << " corr_avg= " << corr_avg / corr_nn << std::endl;
				std::cerr << " corr_min= " << corr_min << std::endl;
				std::cerr << " corr_max= " << corr_max << std::endl;
#endif
			}

			// Free Mconv before windowToOridimRealSpace allocates padoridim^3, and clear fReal pointer safely
			Mconv.clear();
			transformer.fReal = NULL;
			transformer.dataPtr = NULL;
		}
		else
		{
			RCTOC(ReconTimer,ReconS_5);
		}

		RCTIC(ReconTimer,ReconS_7);

#ifdef DEBUG_RECONSTRUCT
		Image<double> tttt;
		tttt()=Fnewweight;
		tttt.write("reconstruct_gridding_weight.spi");
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fconv)
		{
			DIRECT_MULTIDIM_ELEM(ttt(), n) = abs(DIRECT_MULTIDIM_ELEM(Fconv, n));
		}
		ttt.write("reconstruct_gridding_correction_term.spi");
#endif


		// Clear memory
		Fweight.clear();

		// Note that Fnewweight now holds the approximation of the inverse of the weights on a regular grid

		// Now do the actual reconstruction with the data array
		// Apply the iteratively determined weight
		Projector::decenter(data, Fconv, max_r2);
		{
			Complex* fcp = MULTIDIM_ARRAY(Fconv);
			double* fnwp = MULTIDIM_ARRAY(Fnewweight);
			#pragma omp parallel for schedule(static) if(use_omp)
			for (long int n = 0; n < fcsz; n++)
			{
#ifdef  RELION_SINGLE_PRECISION
				if (fnwp[n] > 1e20)
					fnwp[n] = 1e20;
#endif
				fcp[n].real *= fnwp[n];
				fcp[n].imag *= fnwp[n];
			}
		}

		// Clear memory
		Fnewweight.clear();

		RCTOC(ReconTimer,ReconS_7);
	} // end if !skip_gridding

// Gridding theory says one now has to interpolate the fine grid onto the coarse one using a blob kernel
// and then do the inverse transform and divide by the FT of the blob (i.e. do the gridding correction)
// In practice, this gives all types of artefacts (perhaps I never found the right implementation?!)
// Therefore, window the Fourier transform and then do the inverse transform
	bool phase_b_done_on_gpu = false;
//#define RECONSTRUCT_CONVOLUTE_BLOB
#ifdef RECONSTRUCT_CONVOLUTE_BLOB

	// Apply the same blob-convolution as above to the data array
	// Mask real-space map beyond its original size to prevent aliasing in the downsampling step below
	RCTIC(ReconTimer,ReconS_8);
	convoluteBlobRealSpace(transformer, true);
	RCTOC(ReconTimer,ReconS_8);
	RCTIC(ReconTimer,ReconS_9);
	// Now just pick every 3rd pixel in Fourier-space (i.e. down-sample)
	// and do a final inverse FT
	if (ref_dim == 2)
		vol_out.resize(ori_size, ori_size);
	else
		vol_out.resize(ori_size, ori_size, ori_size);
	RCTOC(ReconTimer,ReconS_9);
	RCTIC(ReconTimer,ReconS_10);
	FourierTransformer transformer2;
	MultidimArray<Complex > Ftmp;
	transformer2.setReal(vol_out); // cannot use the first transformer because Fconv is inside there!!
	transformer2.getFourierAlias(Ftmp);
	RCTOC(ReconTimer,ReconS_10);
	RCTIC(ReconTimer,ReconS_11);
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Ftmp)
	{
		if (kp * kp + ip * ip + jp * jp < r_max * r_max)
		{
			DIRECT_A3D_ELEM(Ftmp, k, i, j) = FFTW_ELEM(Fconv, kp * padding_factor, ip * padding_factor, jp * padding_factor);
		}
		else
		{
			DIRECT_A3D_ELEM(Ftmp, k, i, j) = 0.;
		}
	}
	RCTOC(ReconTimer,ReconS_11);
	RCTIC(ReconTimer,ReconS_13);
	CenterFFTbySign(Ftmp);
	RCTOC(ReconTimer,ReconS_13);
	RCTIC(ReconTimer,ReconS_12);
	// inverse FFT leaves result in vol_out
	transformer2.inverseFourierTransform();
	RCTOC(ReconTimer,ReconS_12);
	RCTIC(ReconTimer,ReconS_14);
	// Un-normalize FFTW (because original FFTs were done with the size of 2D FFTs)
	if (ref_dim==3)
		vol_out /= ori_size;
	RCTOC(ReconTimer,ReconS_14);
	RCTIC(ReconTimer,ReconS_15);
	// Mask out corners to prevent aliasing artefacts
	softMaskOutsideMap(vol_out);
	RCTOC(ReconTimer,ReconS_15);
	RCTIC(ReconTimer,ReconS_16);
	// Gridding correction for the blob
	RFLOAT normftblob = tab_ftblob(0.);
	FOR_ALL_ELEMENTS_IN_ARRAY3D(vol_out)
	{

		RFLOAT r = sqrt((RFLOAT)(k*k+i*i+j*j));
		RFLOAT rval = r / (ori_size * padding_factor);
		A3D_ELEM(vol_out, k, i, j) /= tab_ftblob(rval) / normftblob;
		//if (k==0 && i==0)
		//	std::cerr << " j= " << j << " rval= " << rval << " tab_ftblob(rval) / normftblob= " << tab_ftblob(rval) / normftblob << std::endl;
	}
	RCTOC(ReconTimer,ReconS_16);

#else

	// rather than doing the blob-convolution to downsample the data array, do a windowing operation:
	// This is the same as convolution with a SINC. It seems to give better maps.
	// Then just make the blob look as much as a SINC as possible....
	// The "standard" r1.9, m2 and a15 blob looks quite like a sinc until the first zero (perhaps that's why it is standard?)
	//for (RFLOAT r = 0.1; r < 10.; r+=0.01)
	//{
	//	RFLOAT sinc = sin(PI * r / padding_factor ) / ( PI * r / padding_factor);
	//	std::cout << " r= " << r << " sinc= " << sinc << " blob= " << blob_val(r, blob) << std::endl;
	//}

	// Now do inverse FFT, window to original size, softMaskOutsideMap, and griddingCorrect
#if defined(_CUDA_ENABLED) && !defined(DEBUG_RECONSTRUCT)
	if (do_gpu && ref_dim == 3)
	{
		const bool is_nn = (interpolator == NEAREST_NEIGHBOUR && r_min_nn == 0);
		const bool is_tri = (interpolator == TRILINEAR || (interpolator == NEAREST_NEIGHBOUR && r_min_nn > 0));
		if (is_nn || is_tri)
		{
			int padoridim = ROUND(padding_factor * ori_size);
			padoridim += padoridim % 2;
			const double normfft = (data_dim == 3)
				? (double)(padding_factor * padding_factor * padding_factor)
				: (double)(padding_factor * padding_factor * padding_factor * ori_size);

			RCTIC(ReconTimer,ReconS_17);
			vol_out.reshape(ori_size, ori_size, ori_size);
			phase_b_done_on_gpu = cudaReconstructWindowToRealSpace3D(
				MULTIDIM_ARRAY(Fconv), pad_size, padoridim, ori_size,
				(double)padding_factor, normfft, is_nn,
				MULTIDIM_ARRAY(vol_out), gpu_dev_id, min_free_gpu_bytes);
			if (phase_b_done_on_gpu)
			{
				vol_out.setXmippOrigin();
			}
			else
			{
				vol_out.clear();
			}
			RCTOC(ReconTimer,ReconS_17);
		}
	}
#endif

	if (!phase_b_done_on_gpu)
	{
		RCTIC(ReconTimer,ReconS_17);
		windowToOridimRealSpace(transformer, vol_out, printTimes);
		RCTOC(ReconTimer,ReconS_17);
	}
#endif

	if (!phase_b_done_on_gpu)
	{
#ifdef DEBUG_RECONSTRUCT
		ttt()=vol_out;
		ttt.write("reconstruct_before_gridding_correction.spi");
#endif

		// Correct for the linear/nearest-neighbour interpolation that led to the data array
		RCTIC(ReconTimer,ReconS_18);
		griddingCorrect(vol_out);
		RCTOC(ReconTimer,ReconS_18);
	}

	RCTIC(ReconTimer,ReconS_23);

	if (ext_transformer == NULL)
	{
		// Clear local transformer plans without calling global fftw_cleanup() (which destroys FFTW thread pool/wisdom!)
		transformer.clear();
	}
	else
	{
		// Release Fourier buffer while preserving cached FFTW plans in *ext_transformer for reuse
		transformer.fFourier.clear();
		transformer.fReal = NULL;
		transformer.dataPtr = NULL;
	}
	// Now can use extra mem to move data into smaller array space
	vol_out.shrinkToFit();

	RCTOC(ReconTimer,ReconS_23);

#ifdef TIMING
	if(printTimes)
		ReconTimer.printTimes(true);
#endif


#ifdef DEBUG_RECONSTRUCT
	std::cerr<<"done with reconstruct"<<std::endl;
#endif

	if (weight_out != 0)
	{
		weight_out->data = MultidimArray<RFLOAT>(1, ori_size, ori_size, ori_size/2+1);

		Image<RFLOAT> count(ori_size/2+1, ori_size, ori_size);
		count.data.initZeros();

		// downsample while considering padding:

		for (long int z = 0; z < Fweight.zdim; z++)
		for (long int y = 0; y < Fweight.ydim; y++)
		for (long int x = 0; x < Fweight.xdim; x++)
		{
			int xl = x;
			int yl = y < Fweight.ydim/2? y : y - Fweight.ydim;
			int zl = z < Fweight.zdim/2? z : z - Fweight.zdim;

			if (xl == Fweight.xdim - 1
			 || yl == Fweight.ydim/2 || yl == -Fweight.ydim/2 - 1
			 || zl == Fweight.zdim/2 || zl == -Fweight.zdim/2 - 1)
			{
				continue;
			}

			int xx = ROUND(xl / padding_factor);
			int yy = (ROUND(yl / padding_factor) + ori_size) % ori_size;
			int zz = (ROUND(zl / padding_factor) + ori_size) % ori_size;

			if (xx >= 0 && xx < ori_size/2+1
			 && yy >= 0 && yy < ori_size
			 && zz >= 0 && zz < ori_size)
			{
				DIRECT_A3D_ELEM(weight_out->data, zz, yy, xx) += DIRECT_A3D_ELEM(Fweight, z, y, x);
				DIRECT_A3D_ELEM(count.data, zz, yy, xx) += 1.0;
			}
		}

		const double pad3 = padding_factor * padding_factor * padding_factor;

		for (long int z = 0; z < ori_size; z++)
		for (long int y = 0; y < ori_size; y++)
		for (long int x = 0; x < ori_size/2 + 1; x++)
		{
			const RFLOAT c = DIRECT_A3D_ELEM(count.data, z, y, x);

			if (c > 0.0)
			{
				DIRECT_A3D_ELEM(weight_out->data, z, y, x) *= pad3/c;
			}
		}
	}
}

void BackProjector::reweightGrad(int nr_threads)
{
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	const long int z0 = STARTINGZ(data), z1 = FINISHINGZ(data);
	const long int y0 = STARTINGY(data), y1 = FINISHINGY(data);
	const long int x0 = STARTINGX(data), x1 = FINISHINGX(data);
	const bool use_omp = (ZSIZE(data) > 1 && nr_threads > 1 && NZYXSIZE(data) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(dynamic, 2) num_threads(nr_threads) if(use_omp)
	for (long int k = z0; k <= z1; k++)
	{
		const long int k2 = k * k;
		if (k2 >= max_r2) continue;
		for (long int i = y0; i <= y1; i++)
		{
			const long int ki2 = k2 + i * i;
			if (ki2 >= max_r2) continue;
			for (long int j = x0; j <= x1; j++)
			{
				const long int r2 = ki2 + j * j;
				if (r2 < max_r2)
					A3D_ELEM(data, k, i, j) = A3D_ELEM(data, k, i, j) / XMIPP_MAX((RFLOAT)1., A3D_ELEM(weight, k, i, j));
				else if (j >= 0)
					break;
			}
		}
	}
}

void BackProjector::getFristMoment(
		MultidimArray<Complex> &mom,
		RFLOAT lambda,
		int nr_threads)
{
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);

	mom.setXmippOrigin();
	mom.xinit = 0;

	const long int msz = NZYXSIZE(mom);
	const Complex *mp = MULTIDIM_ARRAY(mom);
	const bool use_omp_sum = (nr_threads > 1 && msz > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	double sum_re = 0., sum_im = 0.;
	#pragma omp parallel for schedule(static) reduction(+:sum_re, sum_im) num_threads(nr_threads) if(use_omp_sum)
	for (long int n = 0; n < msz; n++)
	{
		sum_re += (double)mp[n].real;
		sum_im += (double)mp[n].imag;
	}

	const long int z0 = STARTINGZ(data), z1 = FINISHINGZ(data);
	const long int y0 = STARTINGY(data), y1 = FINISHINGY(data);
	const long int x0 = STARTINGX(data), x1 = FINISHINGX(data);
	const bool use_omp = (ZSIZE(data) > 1 && nr_threads > 1 && NZYXSIZE(data) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	if (sum_re == 0. && sum_im == 0.)
	{
		#pragma omp parallel for schedule(dynamic, 2) num_threads(nr_threads) if(use_omp)
		for (long int k = z0; k <= z1; k++)
		{
			const long int k2 = k * k;
			if (k2 >= max_r2) continue;
			for (long int i = y0; i <= y1; i++)
			{
				const long int ki2 = k2 + i * i;
				if (ki2 >= max_r2) continue;
				for (long int j = x0; j <= x1; j++)
				{
					const long int r2 = ki2 + j * j;
					if (r2 < max_r2)
						A3D_ELEM(mom, k, i, j) = A3D_ELEM(data, k, i, j);
					else if (j >= 0)
						break;
				}
			}
		}
	}
	else
	{
		const RFLOAT one_minus_lambda = (RFLOAT)1. - lambda;
		#pragma omp parallel for schedule(dynamic, 2) num_threads(nr_threads) if(use_omp)
		for (long int k = z0; k <= z1; k++)
		{
			const long int k2 = k * k;
			if (k2 >= max_r2) continue;
			for (long int i = y0; i <= y1; i++)
			{
				const long int ki2 = k2 + i * i;
				if (ki2 >= max_r2) continue;
				for (long int j = x0; j <= x1; j++)
				{
					const long int r2 = ki2 + j * j;
					if (r2 < max_r2)
					{
						Complex m = lambda * A3D_ELEM(mom, k, i, j) + one_minus_lambda * A3D_ELEM(data, k, i, j);
						A3D_ELEM(mom, k, i, j) = m;
					}
					else if (j >= 0)
						break;
				}
			}
		}
	}
}

void BackProjector::getSecondMoment(
		MultidimArray<Complex> &mom,
		MultidimArray<Complex> &data_other,
		RFLOAT lambda,
		int nr_threads)
{
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);

	mom.setXmippOrigin();
	mom.xinit = 0;

	const long int z0 = STARTINGZ(data), z1 = FINISHINGZ(data);
	const long int y0 = STARTINGY(data), y1 = FINISHINGY(data);
	const long int x0 = STARTINGX(data), x1 = FINISHINGX(data);
	const RFLOAT one_minus_lambda = (RFLOAT)1. - lambda;
	const bool use_omp = (ZSIZE(data) > 1 && nr_threads > 1 && NZYXSIZE(data) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(dynamic, 2) num_threads(nr_threads) if(use_omp)
	for (long int k = z0; k <= z1; k++)
	{
		const long int k2 = k * k;
		if (k2 >= max_r2) continue;
		for (long int i = y0; i <= y1; i++)
		{
			const long int ki2 = k2 + i * i;
			if (ki2 >= max_r2) continue;
			for (long int j = x0; j <= x1; j++)
			{
				const long int r2 = ki2 + j * j;
				if (r2 < max_r2)
				{
					const Complex d_val = A3D_ELEM(data, k, i, j);
					const Complex do_val = A3D_ELEM(data_other, k, i, j);
					Complex n = do_val - d_val;
					Complex s = (do_val + d_val) / 2;

					A3D_ELEM(mom, k, i, j).real = lambda * A3D_ELEM(mom, k, i, j).real +
					                              one_minus_lambda * (norm(n) / (norm(s) + 1e-12));
					A3D_ELEM(mom, k, i, j).imag = 0.;
				}
				else if (j >= 0)
					break;
			}
		}
	}
}

void BackProjector::applyMomenta(
		MultidimArray<Complex> &mom1_half1,
		MultidimArray<Complex> &mom1_half2,
		MultidimArray<Complex> &mom2,
		int nr_threads)
{
	const bool do_half = (mom1_half2.nzyxdim == mom1_half1.nzyxdim);
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	const long int z0 = STARTINGZ(data), z1 = FINISHINGZ(data);
	const long int y0 = STARTINGY(data), y1 = FINISHINGY(data);
	const long int x0 = STARTINGX(data), x1 = FINISHINGX(data);
	const bool use_omp = (ZSIZE(data) > 1 && nr_threads > 1 && NZYXSIZE(data) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	// Momentum application + optional FSC noise power estimation -------------------------------
	if (do_half)
	{
		const int spec_sz = ori_size / 2 + 1;
		mom1_noise_power.initZeros(spec_sz);

		MultidimArray<RFLOAT> counter;
		counter.initZeros(spec_sz);

		const int nthr = use_omp ? nr_threads : 1;
		std::vector<std::vector<RFLOAT>> thr_noise(nthr, std::vector<RFLOAT>(spec_sz, 0.));
		std::vector<std::vector<RFLOAT>> thr_cnt(nthr, std::vector<RFLOAT>(spec_sz, 0.));

		#pragma omp parallel num_threads(nthr) if(use_omp)
		{
			const int tid =
#ifdef _OPENMP
				use_omp ? omp_get_thread_num() : 0;
#else
				0;
#endif
			RFLOAT *l_noise = thr_noise[tid].data();
			RFLOAT *l_cnt = thr_cnt[tid].data();

			#pragma omp for schedule(static, 2)
			for (long int k = z0; k <= z1; k++)
			{
				const long int k2 = k * k;
				if (k2 >= max_r2) continue;
				for (long int i = y0; i <= y1; i++)
				{
					const long int ki2 = k2 + i * i;
					if (ki2 >= max_r2) continue;
					for (long int j = x0; j <= x1; j++)
					{
						const long int r2 = ki2 + j * j;
						if (r2 < max_r2)
						{
							const Complex m1 = A3D_ELEM(mom1_half1, k, i, j);
							const Complex m2 = A3D_ELEM(mom1_half2, k, i, j);

							// First and second moment
							Complex g = (m1 + m2) / 2.;
							g /= sqrt(A3D_ELEM(mom2, k, i, j).real) + 1e-12;
							A3D_ELEM(data, k, i, j) = g;

							// Thread-local radial shell histogram for FSC noise power
							const int ires = ROUND(sqrt((RFLOAT)r2) / padding_factor);
							const Complex diff = m1 - m2;
							l_noise[ires] += sqrt(norm(diff));
							l_cnt[ires] += 1;
						}
						else if (j >= 0)
							break;
					}
				}
			}
		}

		// Deterministic sequential shell reduction across threads
		for (int t = 0; t < nthr; t++)
		{
			for (int s = 0; s < spec_sz; s++)
			{
				DIRECT_A1D_ELEM(mom1_noise_power, s) += thr_noise[t][s];
				DIRECT_A1D_ELEM(counter, s) += thr_cnt[t][s];
			}
		}

		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(counter)
		{
			if (DIRECT_A1D_ELEM(counter, i) > 0.)
				DIRECT_A1D_ELEM(mom1_noise_power, i) /= DIRECT_A1D_ELEM(counter, i);
		}
	}
	else
	{
		#pragma omp parallel for schedule(dynamic, 2) num_threads(nr_threads) if(use_omp)
		for (long int k = z0; k <= z1; k++)
		{
			const long int k2 = k * k;
			if (k2 >= max_r2) continue;
			for (long int i = y0; i <= y1; i++)
			{
				const long int ki2 = k2 + i * i;
				if (ki2 >= max_r2) continue;
				for (long int j = x0; j <= x1; j++)
				{
					const long int r2 = ki2 + j * j;
					if (r2 < max_r2)
					{
						Complex g = A3D_ELEM(mom1_half1, k, i, j);
						g /= sqrt(A3D_ELEM(mom2, k, i, j).real) + 1e-12;
						A3D_ELEM(data, k, i, j) = g;
					}
					else if (j >= 0)
						break;
				}
			}
		}
	}
}

void BackProjector::reconstructGrad(
		MultidimArray<RFLOAT> &vol_out,
		const MultidimArray<RFLOAT> &fsc_spectrum,
		RFLOAT grad_stepsize,
		RFLOAT tau2_fudge,
		RFLOAT min_resol_shell,
		bool use_fsc,
		bool printTimes,
		int nr_threads,
		bool do_gpu,
		int gpu_dev_id,
		size_t min_free_gpu_bytes,
		FourierTransformer *ext_transformer)
{
	(void)min_resol_shell;
	const int max_r2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	RFLOAT oversampling_correction = (ref_dim == 3) ? (padding_factor * padding_factor * padding_factor) : (padding_factor * padding_factor);
	(void)oversampling_correction;

#ifdef _CUDA_ENABLED
	if (do_gpu && ref_dim == 3)
	{
		int padoridim = ROUND(padding_factor * ori_size);
		padoridim += padoridim % 2;
		const double eff_pad = (double)((float)padoridim / (float)ori_size);
		const int ppref_r_max = XMIPP_MIN(r_max, ori_size / 2);
		const int expected_pad_size = 2 * (ROUND(eff_pad * ppref_r_max) + 1) + 1;

		if (XSIZE(vol_out) == ori_size && YSIZE(vol_out) == ori_size && ZSIZE(vol_out) == ori_size &&
		    MULTIDIM_ARRAY(vol_out) != NULL && MULTIDIM_ARRAY(data) != NULL &&
		    ZSIZE(data) == pad_size && YSIZE(data) == pad_size && XSIZE(data) == pad_size / 2 + 1 &&
		    pad_size == expected_pad_size &&
		    std::fabs(eff_pad - (double)padding_factor) < 1e-6)
		{
			const double normfft = (data_dim == 3)
				? (double)(padding_factor * padding_factor * padding_factor)
				: (double)(padding_factor * padding_factor * padding_factor * ori_size);

			MultidimArray<RFLOAT> gpu_vol_out;
			gpu_vol_out.reshape(ori_size, ori_size, ori_size);

			const RFLOAT *h_fsc = (XSIZE(fsc_spectrum) > 0) ? MULTIDIM_ARRAY(fsc_spectrum) : NULL;
			const int fsc_len = (int)XSIZE(fsc_spectrum);
			const RFLOAT *h_mom1_noise = (mom1_noise_power.nzyxdim > 0) ? MULTIDIM_ARRAY(mom1_noise_power) : NULL;
			const int mom1_noise_len = (int)XSIZE(mom1_noise_power);

			bool grad_gpu_ok = false;
			if (vdam_mstep::vdamGpuMstepMode() > 0)
			{
				grad_gpu_ok = vdam_mstep::cudaReconstructGrad3DPersistent(
					MULTIDIM_ARRAY(vol_out),
					MULTIDIM_ARRAY(data),
					ori_size,
					pad_size,
					padoridim,
					(double)padding_factor,
					normfft,
					max_r2,
					r_max,
					(double)grad_stepsize,
					(double)tau2_fudge,
					use_fsc,
					h_fsc,
					fsc_len,
					h_mom1_noise,
					mom1_noise_len,
					MULTIDIM_ARRAY(gpu_vol_out),
					gpu_dev_id,
					min_free_gpu_bytes);
			}
			if (!grad_gpu_ok)
			{
				grad_gpu_ok = cudaReconstructGrad3D(
					MULTIDIM_ARRAY(vol_out),
					MULTIDIM_ARRAY(data),
					ori_size,
					pad_size,
					padoridim,
					(double)padding_factor,
					normfft,
					max_r2,
					r_max,
					(double)grad_stepsize,
					(double)tau2_fudge,
					use_fsc,
					h_fsc,
					fsc_len,
					h_mom1_noise,
					mom1_noise_len,
					MULTIDIM_ARRAY(gpu_vol_out),
					gpu_dev_id,
					min_free_gpu_bytes);
			}
			if (grad_gpu_ok)
			{
				vol_out.moveFrom(gpu_vol_out);
				vol_out.setXmippOrigin();
				return;
			}
		}
	}
#else
	(void)do_gpu;
	(void)gpu_dev_id;
	(void)min_free_gpu_bytes;
#endif

	// Calculate Fourier transform of the current reference in the same way as done in the E-step
	MultidimArray<RFLOAT> dummy;
	Projector PPref(ori_size, interpolator, padding_factor, r_min_nn, data_dim);
	PPref.computeFourierTransformMap(vol_out, dummy, r_max * 2, nr_threads, false, true, -1, NULL, false, 0, -1, ext_transformer); // false means no gridding correction

//#define DEBUG_NGD
#ifdef DEBUG_NGD
	std::cerr << " oversampling_correction= " << oversampling_correction << std::endl;
	std::cerr << " subset_size= " << subset_size << std::endl;
	std::cerr << " pad_size= " << pad_size << " PPref.pad_size= " << PPref.pad_size << std::endl;
	std::cerr << " r_max= " << r_max << " PPref.r_max= " << PPref.r_max << std::endl;
	std::cerr << "PPref.data "; PPref.data.printShape(std::cerr);
	std::cerr << "data "; data.printShape(std::cerr);
	std::cerr << "weight "; weight.printShape(std::cerr);
	std::cerr << "Fconv "; Fconv.printShape(std::cerr);
#endif

//#define WRITE_DIFF
#ifdef WRITE_DIFF
	MultidimArray<Complex> Fdiff_cen(PPref.data);
#endif

	const long int z0 = STARTINGZ(data), z1 = FINISHINGZ(data);
	const long int y0 = STARTINGY(data), y1 = FINISHINGY(data);
	const long int x0 = STARTINGX(data), x1 = FINISHINGX(data);
	const bool use_omp = (ZSIZE(data) > 1 && nr_threads > 1 && NZYXSIZE(data) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	const int nthr = use_omp ? nr_threads : 1;

    //---------------------- FSC estimate ----------------------//

	MultidimArray<RFLOAT> fsc_estimate;

	if (!use_fsc)
	{
		const int spec_sz = ori_size / 2 + 1;
		MultidimArray<RFLOAT> prev_power;
		MultidimArray<RFLOAT> counter;
		prev_power.initZeros(spec_sz);
		counter.initZeros(spec_sz);
		fsc_estimate.initZeros(spec_sz);

		std::vector<std::vector<RFLOAT>> thr_prev(nthr, std::vector<RFLOAT>(spec_sz, 0.));
		std::vector<std::vector<RFLOAT>> thr_cnt(nthr, std::vector<RFLOAT>(spec_sz, 0.));

		// First get average Delta^2 from the accumulated gradient in data and weight
		#pragma omp parallel num_threads(nthr) if(use_omp)
		{
			const int tid =
#ifdef _OPENMP
				use_omp ? omp_get_thread_num() : 0;
#else
				0;
#endif
			RFLOAT *l_prev = thr_prev[tid].data();
			RFLOAT *l_cnt = thr_cnt[tid].data();

			#pragma omp for schedule(static, 2)
			for (long int k = z0; k <= z1; k++)
			{
				const long int k2 = k * k;
				if (k2 >= max_r2) continue;
				for (long int i = y0; i <= y1; i++)
				{
					const long int ki2 = k2 + i * i;
					if (ki2 >= max_r2) continue;
					for (long int j = x0; j <= x1; j++)
					{
						const long int r2 = ki2 + j * j;
						if (r2 < max_r2)
						{
							const int ires = ROUND(sqrt((RFLOAT)r2) / padding_factor);
							l_prev[ires] += sqrt(norm(A3D_ELEM(PPref.data, k, i, j)));
							l_cnt[ires] += 1;
						}
						else if (j >= 0)
							break;
					}
				}
			}
		}

		for (int t = 0; t < nthr; t++)
		{
			for (int s = 0; s < spec_sz; s++)
			{
				DIRECT_A1D_ELEM(prev_power, s) += thr_prev[t][s];
				DIRECT_A1D_ELEM(counter, s) += thr_cnt[t][s];
			}
		}

		RFLOAT threshold(0);
		(void)threshold;

		if (mom1_noise_power.nzyxdim > 0)
		{
			// Average power spectra and calculate FSC estimate
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(counter)
			{
				RFLOAT prev = 0.;
				RFLOAT snr = 0.;

				if (DIRECT_A1D_ELEM(counter, i) > 0.)
				{
					prev = DIRECT_A1D_ELEM(prev_power, i) / DIRECT_A1D_ELEM(counter, i);
					DIRECT_A1D_ELEM(prev_power, i) = prev;

					if (DIRECT_A1D_ELEM(mom1_noise_power, i) > 0.)
						snr = 2 * tau2_fudge * prev / DIRECT_A1D_ELEM(mom1_noise_power, i);

					RFLOAT f = snr / (1 + snr);
					DIRECT_A1D_ELEM(fsc_estimate, i) = XMIPP_MIN(XMIPP_MAX(f, DIRECT_A1D_ELEM(fsc_spectrum, i)), 1);
				}
			}
		}
		else
			fsc_estimate += 1;

		tau2_fudge = 1;
	}
	else
		fsc_estimate = fsc_spectrum;

    //---------------------- Make gradient update ----------------------//

	const RFLOAT *fsc_p = MULTIDIM_ARRAY(fsc_estimate);
	#pragma omp parallel for schedule(dynamic, 2) num_threads(nthr) if(use_omp)
	for (long int k = z0; k <= z1; k++)
	{
		const long int k2 = k * k;
		if (k2 >= max_r2) continue;
		for (long int i = y0; i <= y1; i++)
		{
			const long int ki2 = k2 + i * i;
			if (ki2 >= max_r2) continue;
			for (long int j = x0; j <= x1; j++)
			{
				const long int r2 = ki2 + j * j;
				if (r2 < max_r2)
				{
					const int ires = ROUND(sqrt((RFLOAT)r2) / padding_factor);
					const RFLOAT fsc = fsc_p[ires];

					Complex Fgrad = fsc * A3D_ELEM(data, k, i, j) - (1. - fsc) / tau2_fudge * A3D_ELEM(PPref.data, k, i, j);
					A3D_ELEM(PPref.data, k, i, j) += grad_stepsize * Fgrad;
				}
				else if (j >= 0)
					break;
			}
		}
	}
#ifdef WRITE_DIFF
	{
		FourierTransformer diff_transformer;
		diff_transformer.setReal(vol_out);
		MultidimArray<Complex>& Ftmp = diff_transformer.getFourierReference();
		Projector::decenter(data, Ftmp, max_r2);
		Image<RFLOAT> Idiff;
		windowToOridimRealSpace(diff_transformer, Idiff(), printTimes);
		Idiff.write("diff.mrc");
	}
#endif

	// Allocate Fconv directly without fake setReal(vol_out) so cached padoridim FFTW plans
	// in *ext_transformer remain intact across computeFourierTransformMap & windowToOridimRealSpace!
	FourierTransformer local_transformer;
	FourierTransformer &transformer = (ext_transformer != NULL) ? *ext_transformer : local_transformer;
	MultidimArray<Complex>& Fconv = transformer.getFourierReference();
	if (ref_dim == 2)
		Fconv.reshape(1, pad_size, pad_size / 2 + 1);
	else
		Fconv.reshape(pad_size, pad_size, pad_size / 2 + 1);
	vol_out.clear();

	Projector::decenter(PPref.data, Fconv, max_r2);
	PPref.data.clear();
//	RCTIC(ReconTimer,ReconS_17);
	windowToOridimRealSpace(transformer, vol_out, printTimes);
//	RCTOC(ReconTimer,ReconS_17);

	if (ext_transformer == NULL)
	{
		transformer.clear();
	}
	else
	{
		transformer.fFourier.clear();
		transformer.fReal = NULL;
		transformer.dataPtr = NULL;
	}

#ifdef DEBUG_NGD
	Image<RFLOAT> Itmp;
	Itmp()=vol_out;
	Itmp.write("debug.spi");
#endif
}

void BackProjector::symmetrise(int nr_helical_asu, RFLOAT helical_twist, RFLOAT helical_rise, int threads,
		bool use_gpu, int gpu_dev_id, size_t min_free_gpu_bytes)
{
	// First make sure the input arrays are obeying Hermitian symmetry,
	// which is assumed in the rotation operators of both helical and point group symmetry
	enforceHermitianSymmetry(threads);

	// Then apply helical and point group symmetry (order irrelevant?)
	applyHelicalSymmetry(nr_helical_asu, helical_twist, helical_rise, threads);

	applyPointGroupSymmetry(threads, use_gpu, gpu_dev_id, min_free_gpu_bytes);
}

void BackProjector::enforceHermitianSymmetry(int nr_threads)
{
	const int z0 = STARTINGZ(data);
	const int z1 = FINISHINGZ(data);
	const int y1 = FINISHINGY(data);
	const bool use_omp = (ZSIZE(data) > 1 && nr_threads > 1 && ((long int)(z1 - z0 + 1) * (long int)(y1 + 1)) > 4096)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	// S = {(iz, iy) : iy >= (iz<0 ? 0 : 1)} and -S are strictly disjoint bijective pairs -> race-free!
	#pragma omp parallel for schedule(static) num_threads(nr_threads) if(use_omp)
	for (int iz = z0; iz <= z1; iz++)
	{
		// Make sure all points are only included once.
		int starty = (iz < 0) ? 0 : 1;
		for (int iy = starty; iy <= y1; iy++)
		{
			// I just need to sum the two points, not divide by 2!
			Complex fsum = (A3D_ELEM(data, iz, iy, 0) + conj(A3D_ELEM(data, -iz, -iy, 0)));
			A3D_ELEM(data, iz, iy, 0) = fsum;
			A3D_ELEM(data, -iz, -iy, 0) = conj(fsum);
			RFLOAT sum = (A3D_ELEM(weight, iz, iy, 0) + A3D_ELEM(weight, -iz, -iy, 0));
			A3D_ELEM(weight, iz, iy, 0) = sum;
			A3D_ELEM(weight, -iz, -iy, 0) = sum;
		}
	}
}

void BackProjector::applyHelicalSymmetry(int nr_helical_asu, RFLOAT helical_twist, RFLOAT helical_rise, int threads)
{
	if ( (nr_helical_asu < 2) || (ref_dim != 3) )
		return;

	int rmax2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);

	Matrix2D<RFLOAT> R(4, 4); // A matrix from the list
	MultidimArray<RFLOAT> sum_weight(weight);
	MultidimArray<Complex > sum_data(data);

	// First symmetry operator (not stored in SL) is the identity matrix
	int h_min = -nr_helical_asu/2;
	int h_max = -h_min + nr_helical_asu%2;
	for (int hh = h_min; hh < h_max; hh++)
	{
		if (hh == 0) continue; // h==0 is done before the for loop (where sum_data = data)

        RFLOAT rot_ang = hh * (-helical_twist);
		rotation3DMatrix(rot_ang, 'Z', R);
		R.setSmallValuesToZero(); // TODO: invert rotation matrix?

		const RFLOAT r00 = R(0, 0), r01 = R(0, 1);
		const RFLOAT r10 = R(1, 0), r11 = R(1, 1);
		const bool do_zshift = (ABS(helical_rise) > 0.);
		const RFLOAT twopi_zshift = do_zshift ? (2.0 * PI * (hh * helical_rise) / (-ori_size * (RFLOAT)padding_factor)) : 0.;

		// Each k slice of sum_data / sum_weight is strictly thread-exclusive -> zero critical section needed!
		#pragma omp parallel for schedule(dynamic, 2) num_threads(threads)
		for (long int k = STARTINGZ(sum_weight); k <= FINISHINGZ(sum_weight); k++)
		{
			const RFLOAT z = (RFLOAT)k;
			const RFLOAT z2 = z * z;
			if (z2 > rmax2) continue;

			RFLOAT phase_sin = 0., phase_cos = 1.;
			if (do_zshift)
			{
				const RFLOAT dotp = twopi_zshift * z;
#ifdef RELION_SINGLE_PRECISION
				SINCOSF(dotp, &phase_sin, &phase_cos);
#else
				SINCOS(dotp, &phase_sin, &phase_cos);
#endif
			}

			for (long int i = STARTINGY(sum_weight); i <= FINISHINGY(sum_weight); i++)
			{
				const RFLOAT y = (RFLOAT)i;
				const RFLOAT yz2 = z2 + y * y;
				if (yz2 > rmax2) continue;
				for (long int j = STARTINGX(sum_weight); j <= FINISHINGX(sum_weight); j++)
				{
					const RFLOAT x = (RFLOAT)j;
					if (yz2 + x * x <= rmax2)
					{
						RFLOAT xp = x * r00 + y * r01;
						RFLOAT yp = x * r10 + y * r11;
						RFLOAT zp = z;

						bool is_neg_x = xp < 0;
						if (is_neg_x)
						{
							xp = -xp;
							yp = -yp;
							zp = -zp;
						}

						int x0 = FLOOR(xp);
						RFLOAT fx = xp - x0;
						int x1 = x0 + 1;

						int y0 = FLOOR(yp);
						RFLOAT fy = yp - y0;
						y0 -= STARTINGY(data);
						int y1 = y0 + 1;

						int z0 = FLOOR(zp);
						z0 -= STARTINGZ(data);

						Complex d00 = DIRECT_A3D_ELEM(data, z0, y0, x0);
						Complex d01 = DIRECT_A3D_ELEM(data, z0, y0, x1);
						Complex d10 = DIRECT_A3D_ELEM(data, z0, y1, x0);
						Complex d11 = DIRECT_A3D_ELEM(data, z0, y1, x1);
						Complex dx00 = LIN_INTERP(fx, d00, d01);
						Complex dx10 = LIN_INTERP(fx, d10, d11);
						Complex ddd = LIN_INTERP(fy, dx00, dx10);

						if (is_neg_x) ddd = conj(ddd);

						if (do_zshift)
						{
							const RFLOAT c = ddd.real;
							const RFLOAT d = ddd.imag;
							ddd = Complex(phase_cos * c - phase_sin * d, phase_cos * d + phase_sin * c);
						}
						A3D_ELEM(sum_data, k, i, j) += ddd;

						RFLOAT dd00 = DIRECT_A3D_ELEM(weight, z0, y0, x0);
						RFLOAT dd01 = DIRECT_A3D_ELEM(weight, z0, y0, x1);
						RFLOAT dd10 = DIRECT_A3D_ELEM(weight, z0, y1, x0);
						RFLOAT dd11 = DIRECT_A3D_ELEM(weight, z0, y1, x1);
						RFLOAT ddx00 = LIN_INTERP(fx, dd00, dd01);
						RFLOAT ddx10 = LIN_INTERP(fx, dd10, dd11);

						A3D_ELEM(sum_weight, k, i, j) += LIN_INTERP(fy, ddx00, ddx10);
					}
				}
			}
		}
	}

	data.moveFrom(sum_data);
	weight.moveFrom(sum_weight);
}

void BackProjector::applyPointGroupSymmetry(int threads, bool use_gpu, int gpu_dev_id, size_t min_free_gpu_bytes)
{

//#define DEBUG_SYMM
#ifdef DEBUG_SYMM
	std::cerr << " SL.SymsNo()= " << SL.SymsNo() << std::endl;
	std::cerr << " SL.true_symNo= " << SL.true_symNo << std::endl;
#endif

	const int rmax2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
	const int nsym = SL.SymsNo();
	if (nsym > 0 && ref_dim == 3)
	{
		Matrix2D<RFLOAT> L(4, 4), R(4, 4);
		struct SymR3 { RFLOAT r00, r01, r02, r10, r11, r12, r20, r21, r22; };
		std::vector<SymR3> R_mats(nsym);
		for (int isym = 0; isym < nsym; isym++)
		{
			SL.get_matrices(isym, L, R);
			R_mats[isym] = { R(0,0), R(0,1), R(0,2), R(1,0), R(1,1), R(1,2), R(2,0), R(2,1), R(2,2) };
		}

#ifdef _CUDA_ENABLED
		// I49-S3 (adapted from genisvalentin/relion): exact FP64 GPU point-group symmetrisation.
		// RELION_I49_SYMM: 0 = CPU, 1 = GPU (default), 2 = run both and compare.
		static const int i49_symm_mode = [] {
			const char *sp = std::getenv("RELION_STOCK_PARITY");
			if (sp != NULL && sp[0] != '\0' && std::atoi(sp) != 0)
				return 0;
			const char *e = std::getenv("RELION_I49_SYMM");
			return (e == NULL || e[0] == '\0') ? 1 : std::atoi(e);
		}();
		MultidimArray<Complex> symm_gpu_data;
		MultidimArray<RFLOAT> symm_gpu_weight;
		bool symm_gpu_chk = false;
		if (use_gpu && i49_symm_mode > 0 && STARTINGX(data) == 0 && STARTINGX(weight) == 0 &&
		    ZSIZE(data) == ZSIZE(weight) && YSIZE(data) == YSIZE(weight) && XSIZE(data) == XSIZE(weight) &&
		    STARTINGY(data) == STARTINGY(weight) && STARTINGZ(data) == STARTINGZ(weight) &&
		    NSIZE(data) == 1 && NSIZE(weight) == 1)
		{
			std::vector<double> Rs((size_t)nsym * 9);
			for (int isym = 0; isym < nsym; isym++)
			{
				const SymR3 &m = R_mats[isym];
				Rs[9 * isym + 0] = (double)m.r00; Rs[9 * isym + 1] = (double)m.r01; Rs[9 * isym + 2] = (double)m.r02;
				Rs[9 * isym + 3] = (double)m.r10; Rs[9 * isym + 4] = (double)m.r11; Rs[9 * isym + 5] = (double)m.r12;
				Rs[9 * isym + 6] = (double)m.r20; Rs[9 * isym + 7] = (double)m.r21; Rs[9 * isym + 8] = (double)m.r22;
			}
			if (i49_symm_mode == 1)
			{
				if (cudaApplyPointGroupSymmetry3D(
						MULTIDIM_ARRAY(data), MULTIDIM_ARRAY(weight),
						(int)XSIZE(data), (int)YSIZE(data), (int)ZSIZE(data),
						STARTINGY(data), STARTINGZ(data), rmax2,
						Rs.data(), nsym, gpu_dev_id, min_free_gpu_bytes, threads))
					return;
			}
			else if (i49_symm_mode == 2)
			{
				symm_gpu_data = data;
				symm_gpu_weight = weight;
				symm_gpu_chk = cudaApplyPointGroupSymmetry3D(
						MULTIDIM_ARRAY(symm_gpu_data), MULTIDIM_ARRAY(symm_gpu_weight),
						(int)XSIZE(symm_gpu_data), (int)YSIZE(symm_gpu_data), (int)ZSIZE(symm_gpu_data),
						STARTINGY(symm_gpu_data), STARTINGZ(symm_gpu_data), rmax2,
						Rs.data(), nsym, gpu_dev_id, min_free_gpu_bytes, threads);
			}
		}
#else
		(void)use_gpu;
		(void)gpu_dev_id;
		(void)min_free_gpu_bytes;
#endif

		MultidimArray<RFLOAT> sum_weight;
		MultidimArray<Complex > sum_data;

		// First symmetry operator (not stored in SL) is the identity matrix
		sum_weight = weight;
		sum_data = data;

		const long int sz0 = STARTINGZ(sum_weight), sz1 = FINISHINGZ(sum_weight);
		const long int sy0 = STARTINGY(sum_weight), sy1 = FINISHINGY(sum_weight);
		const long int sx0 = STARTINGX(sum_weight), sx1 = FINISHINGX(sum_weight);
		const long int data_sy = STARTINGY(data);
		const long int data_sz = STARTINGZ(data);

		// Accumulate all symmetry operators per voxel in registers (1 volume sweep instead of nsym sweeps!)
		#pragma omp parallel for schedule(dynamic, 2) num_threads(threads)
		for (long int k = sz0; k <= sz1; k++)
		{
			const RFLOAT z = (RFLOAT)k;
			const RFLOAT z2 = z * z;
			if (z2 > rmax2) continue;
			for (long int i = sy0; i <= sy1; i++)
			{
				const RFLOAT y = (RFLOAT)i;
				const RFLOAT yz2 = z2 + y * y;
				if (yz2 > rmax2) continue;
				Complex* sd_row = &A3D_ELEM(sum_data, k, i, 0);
				RFLOAT*  sw_row = &A3D_ELEM(sum_weight, k, i, 0);
				for (long int j = sx0; j <= sx1; j++)
				{
					const RFLOAT x = (RFLOAT)j;
					if (yz2 + x * x > rmax2) continue;

					Complex acc_d = sd_row[j];
					RFLOAT  acc_w = sw_row[j];

					for (int isym = 0; isym < nsym; isym++)
					{
						const SymR3& Rm = R_mats[isym];
						RFLOAT xp = x * Rm.r00 + y * Rm.r01 + z * Rm.r02;
						RFLOAT yp = x * Rm.r10 + y * Rm.r11 + z * Rm.r12;
						RFLOAT zp = x * Rm.r20 + y * Rm.r21 + z * Rm.r22;

						const bool is_neg_x = (xp < 0);
						if (is_neg_x)
						{
							xp = -xp;
							yp = -yp;
							zp = -zp;
						}

						const int x0 = FLOOR(xp);
						const RFLOAT fx = xp - x0;
						const int x1 = x0 + 1;

						int y0 = FLOOR(yp);
						const RFLOAT fy = yp - y0;
						y0 -= data_sy;
						const int y1 = y0 + 1;

						int z0 = FLOOR(zp);
						const RFLOAT fz = zp - z0;
						z0 -= data_sz;
						const int z1 = z0 + 1;

						const Complex d000 = DIRECT_A3D_ELEM(data, z0, y0, x0);
						const Complex d001 = DIRECT_A3D_ELEM(data, z0, y0, x1);
						const Complex d010 = DIRECT_A3D_ELEM(data, z0, y1, x0);
						const Complex d011 = DIRECT_A3D_ELEM(data, z0, y1, x1);
						const Complex d100 = DIRECT_A3D_ELEM(data, z1, y0, x0);
						const Complex d101 = DIRECT_A3D_ELEM(data, z1, y0, x1);
						const Complex d110 = DIRECT_A3D_ELEM(data, z1, y1, x0);
						const Complex d111 = DIRECT_A3D_ELEM(data, z1, y1, x1);

						const Complex dx00 = LIN_INTERP(fx, d000, d001);
						const Complex dx01 = LIN_INTERP(fx, d100, d101);
						const Complex dx10 = LIN_INTERP(fx, d010, d011);
						const Complex dx11 = LIN_INTERP(fx, d110, d111);

						const Complex dxy0 = LIN_INTERP(fy, dx00, dx10);
						const Complex dxy1 = LIN_INTERP(fy, dx01, dx11);
						const Complex val_d = LIN_INTERP(fz, dxy0, dxy1);
						if (is_neg_x)
							acc_d += conj(val_d);
						else
							acc_d += val_d;

						const RFLOAT dd000 = DIRECT_A3D_ELEM(weight, z0, y0, x0);
						const RFLOAT dd001 = DIRECT_A3D_ELEM(weight, z0, y0, x1);
						const RFLOAT dd010 = DIRECT_A3D_ELEM(weight, z0, y1, x0);
						const RFLOAT dd011 = DIRECT_A3D_ELEM(weight, z0, y1, x1);
						const RFLOAT dd100 = DIRECT_A3D_ELEM(weight, z1, y0, x0);
						const RFLOAT dd101 = DIRECT_A3D_ELEM(weight, z1, y0, x1);
						const RFLOAT dd110 = DIRECT_A3D_ELEM(weight, z1, y1, x0);
						const RFLOAT dd111 = DIRECT_A3D_ELEM(weight, z1, y1, x1);

						const RFLOAT ddx00 = LIN_INTERP(fx, dd000, dd001);
						const RFLOAT ddx01 = LIN_INTERP(fx, dd100, dd101);
						const RFLOAT ddx10 = LIN_INTERP(fx, dd010, dd011);
						const RFLOAT ddx11 = LIN_INTERP(fx, dd110, dd111);

						const RFLOAT ddxy0 = LIN_INTERP(fy, ddx00, ddx10);
						const RFLOAT ddxy1 = LIN_INTERP(fy, ddx01, ddx11);
						acc_w += LIN_INTERP(fz, ddxy0, ddxy1);
					}

					sd_row[j] = acc_d;
					sw_row[j] = acc_w;
				}
			}
		}

		data.moveFrom(sum_data);
		weight.moveFrom(sum_weight);
#ifdef _CUDA_ENABLED
		if (symm_gpu_chk)
		{
			double max_d = 0., max_w = 0., ref_d = 0., ref_w = 0.;
			const size_t n = MULTIDIM_SIZE(data);
			for (size_t i = 0; i < n; i++)
			{
				ref_d = std::max(ref_d, std::max(std::fabs((double)data.data[i].real), std::fabs((double)data.data[i].imag)));
				max_d = std::max(max_d, std::max(std::fabs((double)data.data[i].real - (double)symm_gpu_data.data[i].real),
				                                 std::fabs((double)data.data[i].imag - (double)symm_gpu_data.data[i].imag)));
				ref_w = std::max(ref_w, std::fabs((double)weight.data[i]));
				max_w = std::max(max_w, std::fabs((double)weight.data[i] - (double)symm_gpu_weight.data[i]));
			}
			const double rel_d = (ref_d > 0.) ? max_d / ref_d : max_d;
			const double rel_w = (ref_w > 0.) ? max_w / ref_w : max_w;
			std::fprintf(stderr, "I49_SYMM_CHECK nsym=%d n=%zu rel_data=%.3e rel_weight=%.3e\n", nsym, n, rel_d, rel_w);
			if (!std::isfinite(rel_d) || !std::isfinite(rel_w) || rel_d > 1e-12 || rel_w > 1e-12)
				REPORT_ERROR("I49_SYMM_CHECK: GPU point-group symmetry differs from CPU beyond 1e-12");
		}
#endif
	}
}

void BackProjector::convoluteBlobRealSpace(FourierTransformer &transformer, bool do_mask)
{
	MultidimArray<RFLOAT> Mconv;
	const int padhdim = pad_size / 2;

	if (ref_dim == 2)
		Mconv.reshape(pad_size, pad_size);
	else
		Mconv.reshape(pad_size, pad_size, pad_size);

	transformer.setReal(Mconv);
	transformer.inverseFourierTransform();

	const RFLOAT normftblob = tab_ftblob(0.);
	const RFLOAT inv_normftblob = (RFLOAT)1.0 / normftblob;
	const RFLOAT inv_oripad = (RFLOAT)1.0 / (RFLOAT)(ori_size * padding_factor);
	const RFLOAT mask_rval = (RFLOAT)1.0 / ((RFLOAT)2.0 * (RFLOAT)padding_factor);
	const long int mz = ZSIZE(Mconv), my = YSIZE(Mconv), mx = XSIZE(Mconv);
	const bool use_omp = (ref_dim == 3 && NZYXSIZE(Mconv) > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = 0; k < mz; k++)
	{
		const long int kp = (k < padhdim) ? k : (k - pad_size);
		const long int kp2 = kp * kp;
		for (long int i = 0; i < my; i++)
		{
			const long int ip = (i < padhdim) ? i : (i - pad_size);
			const long int ki2 = kp2 + ip * ip;
			RFLOAT* mrow = &DIRECT_A3D_ELEM(Mconv, k, i, 0);
			for (long int j = 0; j < mx; j++)
			{
				const long int jp = (j < padhdim) ? j : (j - pad_size);
				const RFLOAT rval = sqrt((RFLOAT)(ki2 + jp * jp)) * inv_oripad;
				if (do_mask && rval > mask_rval)
					mrow[j] = 0.;
				else
					mrow[j] *= tab_ftblob(rval) * inv_normftblob;
			}
		}
	}

	transformer.FourierTransform();
	transformer.fReal = NULL;
	transformer.dataPtr = NULL;
}

void BackProjector::windowToOridimRealSpace(FourierTransformer &transformer, MultidimArray<RFLOAT> &Mout, bool printTimes)
{

#ifdef TIMING
	Timer OriDimTimer;
	int OriDim1  = OriDimTimer.setNew(" OrD1_getFourier ");
	int OriDim2  = OriDimTimer.setNew(" OrD2_windowFFT ");
	int OriDim3  = OriDimTimer.setNew(" OrD3_reshape ");
	int OriDim4  = OriDimTimer.setNew(" OrD4_setReal ");
	int OriDim5  = OriDimTimer.setNew(" OrD5_invFFT ");
	int OriDim6  = OriDimTimer.setNew(" OrD6_centerFFT ");
	int OriDim7  = OriDimTimer.setNew(" OrD7_window ");
	int OriDim8  = OriDimTimer.setNew(" OrD8_norm ");
	int OriDim9  = OriDimTimer.setNew(" OrD9_softMask ");
#endif

	RCTIC(OriDimTimer,OriDim1);
	MultidimArray<Complex>& Fin = transformer.getFourierReference();
	RCTOC(OriDimTimer,OriDim1);
	RCTIC(OriDimTimer,OriDim2);
	MultidimArray<Complex > Ftmp;
	// Size of padded real-space volume
	int padoridim = ROUND(padding_factor * ori_size);
	// make sure padoridim is even
	padoridim += padoridim%2;
	RFLOAT normfft;

	// Wave 14B (D6b, adapted from moritztng/tt-cryo relion5-window-ifft-pruned):
	// For 3D padded CPU reconstructions (e.g., 720^3 -> 360^3 or 1024^3 -> 512^3 on VRAM fallback),
	// replace windowFourierTransform(padoridim) + CenterFFTbySign + full padoridim^3 iFFT + crop + scale
	// with a pruned separable 3D iFFT that never allocates padoridim^3 arrays.
#if !defined(MKLFFT)
	static const int d6_win_pruned_mode = []() {
		const char *e = std::getenv("RELION_WINDOW_PRUNED");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	const int Zin = (int)ZSIZE(Fin), Yin = (int)YSIZE(Fin), Xin = (int)XSIZE(Fin);
	const bool can_pruned_win = (d6_win_pruned_mode > 0) &&
		(ref_dim == 3) && (ori_size > 0) && (ori_size % 2 == 0) && (padoridim >= ori_size) && (padoridim % 2 == 0) &&
		(padoridim > ori_size || Yin < padoridim) &&
		(Zin == Yin) && (Yin / 2 + 1 == Xin) && (Xin <= padoridim / 2 + 1) && (Yin <= padoridim);
	if (can_pruned_win)
	{
#ifdef RELION_SINGLE_PRECISION
		typedef fftwf_complex d6_cplx;
		typedef fftwf_plan d6_plan;
#define D6_FFTW(fn) fftwf_##fn
#else
		typedef fftw_complex d6_cplx;
		typedef fftw_plan d6_plan;
#define D6_FFTW(fn) fftw_##fn
#endif
		const int P = padoridim, Ph = P / 2 + 1, N = ori_size, w0 = P / 2 - N / 2;
		if (data_dim == 3)
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor);
		else
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor * ori_size);
		const RFLOAT inv_norm = (RFLOAT)1.0 / normfft;
		const bool apply_sphere = (Ph > Xin);
		const long int max_r2_in = (long int)(Xin - 1) * (long int)(Xin - 1);

		MultidimArray<Complex> Fin_ref;
		if (d6_win_pruned_mode == 2)
			Fin_ref = Fin;

		// Precompute logical frequencies and target indices in even P-grid for Fin's Z/Y axes
		std::vector<int> f_in(Yin), o_idx(Yin);
		for (int m = 0; m < Yin; m++)
		{
			const int f = (m < Xin) ? m : (m - Yin);
			f_in[m] = f;
			o_idx[m] = (f < 0) ? (f + P) : f;
		}

		// Create 1D plans inside shared FourierTransformer_fftw_plan lock with 1 thread
		d6_plan pz = NULL, py = NULL, px = NULL;
		d6_cplx *plan_a = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * P);
		d6_cplx *plan_b = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * P);
		RFLOAT *plan_r = (RFLOAT *)D6_FFTW(malloc)(sizeof(RFLOAT) * P);
		if (!plan_a || !plan_b || !plan_r)
			REPORT_ERROR("BackProjector::windowToOridimRealSpace(D6): out of memory for plan scratch");
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
#if defined(HAVE_FFTW_THREADS)
			D6_FFTW(plan_with_nthreads)(1);
#endif
			pz = D6_FFTW(plan_dft_1d)(P, plan_a, plan_b, FFTW_BACKWARD, FFTW_ESTIMATE);
			py = pz;
			px = D6_FFTW(plan_dft_c2r_1d)(P, plan_a, plan_r, FFTW_ESTIMATE);
#if defined(HAVE_FFTW_THREADS)
			D6_FFTW(plan_with_nthreads)(FourierTransformer::getFftwPlanThreads());
#endif
		}
		D6_FFTW(free)(plan_a); D6_FFTW(free)(plan_b); D6_FFTW(free)(plan_r);

		const size_t t1_sz = (size_t)N * (size_t)Yin * (size_t)Xin;
		const size_t t2_sz = (size_t)N * (size_t)N * (size_t)Xin;
		std::vector<Complex> T1(t1_sz, Complex(0., 0.));
		std::vector<Complex> T2(t2_sz);
		Mout.resizeNoCp(1, N, N, N);

		const bool use_omp =
#ifdef _OPENMP
			!omp_in_parallel()
#else
			false
#endif
			;

		#pragma omp parallel if(use_omp)
		{
			d6_cplx *a = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * P);
			d6_cplx *b = (d6_cplx *)D6_FFTW(malloc)(sizeof(d6_cplx) * P);
			RFLOAT *rout = (RFLOAT *)D6_FFTW(malloc)(sizeof(RFLOAT) * P);
			if (!a || !b || !rout)
				REPORT_ERROR("BackProjector D6 pruned 3D inverse FFT: fftw_malloc failed");

			// Pass 1: Z inverse 1D FFTs for active (i_in, jp) pencils -> crop Z to [w0 .. w0+N-1]
			#pragma omp for collapse(2) schedule(dynamic, 32)
			for (int i_in = 0; i_in < Yin; i_in++)
			{
				for (int jp = 0; jp < Xin; jp++)
				{
					const long int ip = f_in[i_in];
					const long int ip2_jp2 = ip * ip + (long int)jp * (long int)jp;
					if (apply_sphere && ip2_jp2 > max_r2_in)
						continue;
					memset(a, 0, sizeof(d6_cplx) * P);
					for (int k_in = 0; k_in < Zin; k_in++)
					{
						const long int kp = f_in[k_in];
						if (apply_sphere && (kp * kp + ip2_jp2 > max_r2_in))
							continue;
						Complex v = DIRECT_A3D_ELEM(Fin, k_in, i_in, jp);
						// CenterFFTbySign on even P-grid uses logical (kp ^ ip ^ jp) & 1
						if (((kp ^ ip ^ (long int)jp) & 1L) != 0L)
						{
							v.real = -v.real;
							v.imag = -v.imag;
						}
						const int ok = o_idx[k_in];
						a[ok][0] = v.real;
						a[ok][1] = v.imag;
					}
					D6_FFTW(execute_dft)(pz, a, b);
					for (int z = 0; z < N; z++)
					{
						const d6_cplx &vz = b[w0 + z];
						T1[((size_t)z * (size_t)Yin + (size_t)i_in) * (size_t)Xin + (size_t)jp] = Complex(vz[0], vz[1]);
					}
				}
			}

			// Pass 2: Y inverse 1D FFTs for each (z, jp) -> crop Y to [w0 .. w0+N-1]
			#pragma omp for collapse(2) schedule(static)
			for (int z = 0; z < N; z++)
			{
				for (int jp = 0; jp < Xin; jp++)
				{
					memset(a, 0, sizeof(d6_cplx) * P);
					const Complex *src_z = &T1[(size_t)z * (size_t)Yin * (size_t)Xin + (size_t)jp];
					for (int i_in = 0; i_in < Yin; i_in++)
					{
						const Complex &v = src_z[(size_t)i_in * (size_t)Xin];
						const int oi = o_idx[i_in];
						a[oi][0] = v.real;
						a[oi][1] = v.imag;
					}
					D6_FFTW(execute_dft)(py, a, b);
					Complex *dst_z = &T2[(size_t)z * (size_t)N * (size_t)Xin + (size_t)jp];
					for (int y = 0; y < N; y++)
					{
						const d6_cplx &vy = b[w0 + y];
						dst_z[(size_t)y * (size_t)Xin] = Complex(vy[0], vy[1]);
					}
				}
			}

			// Pass 3: X inverse 1D c2r FFTs for each (z, y) -> crop X to [w0 .. w0+N-1] and scale by 1/normfft
			#pragma omp for collapse(2) schedule(static)
			for (int z = 0; z < N; z++)
			{
				for (int y = 0; y < N; y++)
				{
					memset(a, 0, sizeof(d6_cplx) * Ph);
					const Complex *src_zy = &T2[((size_t)z * (size_t)N + (size_t)y) * (size_t)Xin];
					for (int jp = 0; jp < Xin; jp++)
					{
						a[jp][0] = src_zy[jp].real;
						a[jp][1] = src_zy[jp].imag;
					}
					D6_FFTW(execute_dft_c2r)(px, a, rout);
					RFLOAT *dst_zy = &DIRECT_A3D_ELEM(Mout, z, y, 0);
					for (int x = 0; x < N; x++)
						dst_zy[x] = rout[w0 + x] * inv_norm;
				}
			}

			D6_FFTW(free)(a);
			D6_FFTW(free)(b);
			D6_FFTW(free)(rout);
		}

		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			D6_FFTW(destroy_plan)(pz);
			D6_FFTW(destroy_plan)(px);
		}
#undef D6_FFTW

		Fin.clear();
		transformer.fReal = NULL;
		Mout.setXmippOrigin();
		softMaskOutsideMap(Mout);

		if (d6_win_pruned_mode == 2)
		{
			FourierTransformer ref_tr;
			ref_tr.getFourierReference() = Fin_ref;
			MultidimArray<Complex> &ref_fin = ref_tr.getFourierReference();
			windowFourierTransform(ref_fin, padoridim);
			MultidimArray<RFLOAT> Mref(padoridim, padoridim, padoridim);
			Mref.setXmippOrigin();
			CenterFFTbySign(ref_fin);
			ref_tr.setReal(Mref);
			ref_tr.inverseFourierTransform();
			Mref.setXmippOrigin();
			Mref.window(FIRST_XMIPP_INDEX(ori_size), FIRST_XMIPP_INDEX(ori_size), FIRST_XMIPP_INDEX(ori_size),
			            LAST_XMIPP_INDEX(ori_size), LAST_XMIPP_INDEX(ori_size), LAST_XMIPP_INDEX(ori_size));
			Mref.setXmippOrigin();
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mref)
				DIRECT_MULTIDIM_ELEM(Mref, n) *= inv_norm;
			softMaskOutsideMap(Mref);
			double max_err = 0.0, max_mag = 1.0;
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mout)
			{
				const double rv = (double)DIRECT_MULTIDIM_ELEM(Mref, n);
				const double gv = (double)DIRECT_MULTIDIM_ELEM(Mout, n);
				max_mag = std::max(max_mag, std::fabs(rv));
				max_err = std::max(max_err, std::fabs(gv - rv));
			}
			if (max_err > 1e-10 * max_mag)
				REPORT_ERROR("RELION_WINDOW_PRUNED=2 self-check mismatch against stock 3D iFFT");
		}
		return;
	}
#endif

//#define DEBUG_WINDOWORIDIMREALSPACE
#ifdef DEBUG_WINDOWORIDIMREALSPACE
	Image<RFLOAT> tt;
	tt().reshape(ZSIZE(Fin), YSIZE(Fin), XSIZE(Fin));
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fin)
	{
		DIRECT_MULTIDIM_ELEM(tt(), n) = abs(DIRECT_MULTIDIM_ELEM(Fin, n));
	}
	tt.write("windoworidim_Fin.spi");
#endif

    // Resize incoming complex array to the correct size
	windowFourierTransform(Fin, padoridim);
	RCTOC(OriDimTimer,OriDim2);
	RCTIC(OriDimTimer,OriDim3);
 	if (ref_dim == 2)
	{
		Mout.reshape(padoridim, padoridim);
		if (data_dim == 2)
			normfft = (RFLOAT)(padding_factor * padding_factor);
		else
			normfft = (RFLOAT)(padding_factor * padding_factor * ori_size);
	}
	else
	{
		Mout.reshape(padoridim, padoridim, padoridim);
		if (data_dim == 3)
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor);
		else
			normfft = (RFLOAT)(padding_factor * padding_factor * padding_factor * ori_size);
	}
	Mout.setXmippOrigin();
	RCTOC(OriDimTimer,OriDim3);

#ifdef DEBUG_WINDOWORIDIMREALSPACE
	tt().reshape(ZSIZE(Fin), YSIZE(Fin), XSIZE(Fin));
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fin)
	{
		DIRECT_MULTIDIM_ELEM(tt(), n) = abs(DIRECT_MULTIDIM_ELEM(Fin, n));
	}
	tt.write("windoworidim_Fresized.spi");
#endif

	// Shift the map back to its origin
	RCTIC(OriDimTimer,OriDim6);
	CenterFFTbySign(Fin);
	RCTOC(OriDimTimer,OriDim6);

	// Do the inverse FFT
	RCTIC(OriDimTimer,OriDim4);
	transformer.setReal(Mout);
	RCTOC(OriDimTimer,OriDim4);
	RCTIC(OriDimTimer,OriDim5);
#ifdef TIMING
	if(printTimes)
		std::cout << std::endl << "FFTrealDims = (" << transformer.fReal->xdim << " , " << transformer.fReal->ydim << " , " << transformer.fReal->zdim << " ) " << std::endl;
#endif
	transformer.inverseFourierTransform();
	RCTOC(OriDimTimer,OriDim5);
	//transformer.inverseFourierTransform(Fin, Mout);
	Fin.clear();
	transformer.fReal = NULL; // Make sure to re-calculate fftw plan
	Mout.setXmippOrigin();

#ifdef DEBUG_WINDOWORIDIMREALSPACE
	tt()=Mout;
	tt.write("windoworidim_Munwindowed.spi");
#endif

	// Window in real-space
	RCTIC(OriDimTimer,OriDim7);
	if (ref_dim==2)
	{
		Mout.window(FIRST_XMIPP_INDEX(ori_size), FIRST_XMIPP_INDEX(ori_size),
				       LAST_XMIPP_INDEX(ori_size), LAST_XMIPP_INDEX(ori_size));
	}
	else
	{
		Mout.window(FIRST_XMIPP_INDEX(ori_size), FIRST_XMIPP_INDEX(ori_size), FIRST_XMIPP_INDEX(ori_size),
				       LAST_XMIPP_INDEX(ori_size), LAST_XMIPP_INDEX(ori_size), LAST_XMIPP_INDEX(ori_size));
	}
	Mout.setXmippOrigin();
	RCTOC(OriDimTimer,OriDim7);
	// Normalisation factor of FFTW
	// The Fourier Transforms are all "normalised" for 2D transforms of size = ori_size x ori_size
	RCTIC(OriDimTimer,OriDim8);
	{
		const RFLOAT inv_norm = (RFLOAT)1.0 / normfft;
		const long int msz = NZYXSIZE(Mout);
		RFLOAT* mp = MULTIDIM_ARRAY(Mout);
		const bool use_omp = (msz > 65536)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) if(use_omp)
		for (long int n = 0; n < msz; n++)
			mp[n] *= inv_norm;
	}
	RCTOC(OriDimTimer,OriDim8);
#ifdef DEBUG_WINDOWORIDIMREALSPACE
	tt()=Mout;
	tt.write("windoworidim_Mwindowed.spi");
#endif

	// Mask out corners to prevent aliasing artefacts
	RCTIC(OriDimTimer,OriDim9);
	softMaskOutsideMap(Mout);
	RCTOC(OriDimTimer,OriDim9);

#ifdef DEBUG_WINDOWORIDIMREALSPACE
	tt()=Mout;
	tt.write("windoworidim_Mwindowed_masked.spi");
	FourierTransformer ttf;
	ttf.FourierTransform(Mout, Fin);
	tt().resize(ZSIZE(Fin), YSIZE(Fin), XSIZE(Fin));
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fin)
	{
		DIRECT_MULTIDIM_ELEM(tt(), n) = abs(DIRECT_MULTIDIM_ELEM(Fin, n));
	}
	tt.write("windoworidim_Fnew.spi");
#endif

#ifdef TIMING
    if(printTimes)
    	OriDimTimer.printTimes(true);
#endif
}
