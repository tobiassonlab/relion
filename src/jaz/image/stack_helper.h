#ifndef NEW_STACK_HELPER_H
#define NEW_STACK_HELPER_H

#include "buffered_image.h"
#include <src/jaz/math/t_complex.h>
#include <src/jaz/math/fft.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>
#include <omp.h>


class NewStackHelper
{
	public:
		
		template <typename T>
		static BufferedImage<T> extractSliceZ(const RawImage<T>& img, int z);
		
		template <typename SrcType, typename DestType>
		static void insertSliceZ(const RawImage<SrcType>& slice, RawImage<DestType>& dest, int z);

        template<class T>
        static BufferedImage<T> getVisibleSlices(const BufferedImage<T> &input, std::vector<bool> isVisible);

		template <typename T>
		static void writeAsStack(const std::vector<RawImage<T>>& vec, std::string fn);
		
		template <typename T>
		static void writeAsStack(const std::vector<BufferedImage<T>>& vec, std::string fn);
		

		template <typename T>
		static void FourierTransformStack(
				const RawImage<T>& stack,
				RawImage<tComplex<T>>& stackOut,
				bool center = true,
				int num_threads = 1,
                FFT::Normalization normalization = FFT::Both);

		static void FourierTransformStack_fast(
				const RawImage<float>& stack,
				RawImage<fComplex>& stackOut,
				bool center = true,
				int num_threads = 1,
                FFT::Normalization normalization = FFT::Both);
		
		template <typename T>
		static BufferedImage<tComplex<T>> FourierTransformStack(
				const RawImage<T>& stack, 
				bool center = true,
				int num_threads = 1,
                FFT::Normalization normalization = FFT::Both);
		
		template <typename T>
		static void inverseFourierTransformStack(
				const RawImage<tComplex<T>>& stack, 
				RawImage<T>& stackOut, 
				bool decenter = true,
				int num_threads = 1,
                FFT::Normalization normalization = FFT::Both);
		
		template <typename T>
		static BufferedImage<T> inverseFourierTransformStack(
				const RawImage<tComplex<T>>& stack,  
				bool decenter = true,
				int num_threads = 1,
                FFT::Normalization normalization = FFT::Both);
		
		template <typename T>
		static void shiftStack(
				const RawImage<tComplex<T>>& stack,
				const std::vector<gravis::d2Vector>& pos,
				RawImage<tComplex<T>>& stackOut,
				bool centered = true,
				int num_threads = 1); 
};

template<typename T>
BufferedImage<T> NewStackHelper::extractSliceZ(const RawImage<T>& img, int z)
{
	const int w = img.xdim;
	const int h = img.ydim;
	const int d = img.zdim;
	
	if (z < 0 || z >= d)
	{
		REPORT_ERROR_STR("NewStackHelper::extractSliceZ: unable to extract slice index " << z
						 << " from " << d << " slices.\n");
	}
	
	BufferedImage<T> out(w,h);
	
	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		out(x,y) = img(x,y,z);
	}
	
	return out;
}

template<typename SrcType, typename DestType>
void NewStackHelper::insertSliceZ(const RawImage<SrcType> &slice, RawImage<DestType> &dest, int z)
{
	const int w = dest.xdim;
	const int h = dest.ydim;
	const int d = dest.zdim;
	
	if (z < 0 || z >= d)
	{
		REPORT_ERROR_STR("NewStackHelper::insertSliceZ: unable to insert slice index " << z
						 << " into " << d << " slices.\n");
	}
	
	if (slice.xdim != w || slice.ydim != h)
	{
		REPORT_ERROR_STR("NewStackHelper::insertSliceZ: image size mismatch - slice: "
						 << slice.xdim << "x" << slice.ydim << ", dest: " 
						 << w << "x" << h << "x" << d << ".\n");
	}
	
	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		dest(x,y,z) = (DestType) slice(x,y);
	}
}

template<typename T>
void NewStackHelper::writeAsStack(const std::vector<RawImage<T>>& vec, std::string fn)
{
	const int fc = vec.size();
	
	if (fc < 1) 
	{
		REPORT_ERROR_STR("NewStackHelper::writeAsStack: unable to write " << fn << " - empty stack.");
	}
	
	const size_t w = vec[0].xdim;
	const size_t h = vec[0].ydim;
	
	BufferedImage<T> out(w,h,fc);
	
	for (int f = 0; f < fc; f++)
	{
		insertSliceZ(vec[f], out, f);
	}
	
	out.write(fn);
}

template<class T>
BufferedImage<T> NewStackHelper::getVisibleSlices(const BufferedImage<T> &input, std::vector<bool> isVisible)
{
    if (input.zdim != isVisible.size()) REPORT_ERROR("getVisibleSlices BUG: input vector isVisible is not the same size as the image");

    long int zzdim = 0;
    for (int z = 0; z < input.zdim; z++) if (isVisible[z]) zzdim++;

    BufferedImage<T>  out(input.xdim,input.ydim,zzdim);

    for (int z = 0, zz = 0; z < input.zdim; z++)
    {
        if (isVisible[z])
        {
            for (int y = 0; y < input.ydim; y++)
                for (int x = 0; x < input.xdim; x++)
                    out(x,y,zz) = input(x,y,z);
            zz++;
        }
    }

    return out;

}


template<typename T>
void NewStackHelper::writeAsStack(const std::vector<BufferedImage<T>>& vec, std::string fn)
{
	const int fc = vec.size();
	
	if (fc < 1) 
	{
		REPORT_ERROR_STR("NewStackHelper::writeAsStack: unable to write " << fn << " - empty stack.");
	}
	
	const size_t w = vec[0].xdim;
	const size_t h = vec[0].ydim;
	
	BufferedImage<T> out(w,h,fc);
	
	for (int f = 0; f < fc; f++)
	{
		insertSliceZ(vec[f], out, f);
	}
	
	out.write(fn);
}

template <typename T>
void NewStackHelper::FourierTransformStack(
		const RawImage<T>& stack,
		RawImage<tComplex<T>>& stackOut,
		bool center,
		int num_threads,
        FFT::Normalization normalization)
{
	const int w = stack.xdim;
	const int h = stack.ydim;
	const int fc = stack.zdim;

	const int wh = w/2 + 1;

	if (relion_tomo::cpuOptMode() > 0)
	{
		if (num_threads <= 1 || fc <= 1 || omp_in_parallel())
		{
			BufferedImage<T> tempRS(w, h);
			BufferedImage<tComplex<T>> tempFS(wh, h);
			for (int f = 0; f < fc; f++)
			{
				for (long int y = 0; y < h; y++)
				for (long int x = 0; x < w; x++)
				{
					tempRS(x, y) = center ? stack((x + w / 2) % w, (y + h / 2) % h, f) : stack(x, y, f);
				}

				FFT::FourierTransform2D_cached(tempRS, tempFS, normalization);

				for (long int y = 0; y < h; y++)
				for (long int x = 0; x < wh; x++)
				{
					stackOut(x, y, f) = tempFS(x, y);
				}
			}
			return;
		}

		std::vector<BufferedImage<T>> tempRS(num_threads);
		std::vector<BufferedImage<tComplex<T>>> tempFS(num_threads);
		for (int t = 0; t < num_threads; t++)
		{
			tempRS[t] = BufferedImage<T>(w, h);
			tempFS[t] = BufferedImage<tComplex<T>>(wh, h);
		}

		#pragma omp parallel for num_threads(num_threads)
		for (int f = 0; f < fc; f++)
		{
			const int t = omp_get_thread_num();

			for (long int y = 0; y < h; y++)
			for (long int x = 0; x < w; x++)
			{
				tempRS[t](x, y) = center ? stack((x + w / 2) % w, (y + h / 2) % h, f) : stack(x, y, f);
			}

			FFT::FourierTransform2D_cached(tempRS[t], tempFS[t], normalization);

			for (long int y = 0; y < h; y++)
			for (long int x = 0; x < wh; x++)
			{
				stackOut(x, y, f) = tempFS[t](x, y);
			}
		}
		return;
	}

	std::vector<BufferedImage<T>> tempRS(num_threads);
	std::vector<BufferedImage<tComplex<T>>> tempFS(num_threads);

	for (int t = 0; t < num_threads; t++)
	{
		tempRS[t] = BufferedImage<T>(w,h);
		tempFS[t] = BufferedImage<tComplex<T>>(wh,h);
	}

	#pragma omp parallel for num_threads(num_threads)
	for (int f = 0; f < fc; f++)
	{
		const int t = omp_get_thread_num();

		for (long int y = 0; y < h; y++)
		for (long int x = 0; x < w; x++)
		{
			tempRS[t](x,y) = center? stack((x+w/2)%w, (y+h/2)%h, f) : stack(x,y,f);
		}

		FFT::FourierTransform(tempRS[t], tempFS[t], normalization);

		for (long int y = 0; y < h; y++)
		for (long int x = 0; x < wh; x++)
		{
			stackOut(x,y,f) = tempFS[t](x,y);
		}
	}
}

template <typename T>
BufferedImage<tComplex<T>> NewStackHelper::FourierTransformStack(
		const RawImage<T>& stack, 
		bool center,
		int num_threads,
        FFT::Normalization normalization)
{
	BufferedImage<tComplex<T>> out(stack.xdim/2 + 1, stack.ydim, stack.zdim);
	FourierTransformStack(stack, out, center, num_threads, normalization);
	return out;
}

template <typename T>
void NewStackHelper::inverseFourierTransformStack(
		const RawImage<tComplex<T>>& stack, 
		RawImage<T>& stackOut, 
		bool decenter,
		int num_threads,
        FFT::Normalization normalization)
{
	const int wh = stack.xdim;
	const int h = stack.ydim;
	const int fc = stack.zdim;
	
	const int w = (wh - 1) * 2;
	
	if (stackOut.xdim != w || stackOut.ydim != h || stackOut.zdim != fc)
	{
		REPORT_ERROR_STR("Extraction::inverseFourierTransformStack: wrong output size: "
						 << stackOut.xdim << "x" << stackOut.ydim << "x" << stackOut.zdim
						 << " (expected: " 
						 << w << "x" << h << "x" << fc << ")");
	}

	if (relion_tomo::cpuOptMode() > 0)
	{
		if (num_threads <= 1 || fc <= 1 || omp_in_parallel())
		{
			BufferedImage<T> tempRS(w, h);
			BufferedImage<tComplex<T>> tempFS(wh, h);

			for (int f = 0; f < fc; f++)
			{
				for (long int y = 0; y < h;  y++)
				for (long int x = 0; x < wh; x++)
				{
					const int mod = decenter ? ((1 - 2 * (x % 2)) * (1 - 2 * (y % 2))) : 1;
					tempFS(x, y) = mod * stack(x, y, f);
				}

				// tempFS is a private scratch buffer; input stack is untouched.
				FFT::inverseFourierTransform2D_cached(tempFS, tempRS, normalization, false);

				for (long int y = 0; y < h; y++)
				for (long int x = 0; x < w; x++)
				{
					stackOut(x, y, f) = tempRS(x, y);
				}
			}
			return;
		}

		std::vector<BufferedImage<T>> tempRS(num_threads);
		std::vector<BufferedImage<tComplex<T>>> tempFS(num_threads);

		for (int t = 0; t < num_threads; t++)
		{
			tempRS[t] = BufferedImage<T>(w, h);
			tempFS[t] = BufferedImage<tComplex<T>>(wh, h);
		}

		#pragma omp parallel for num_threads(num_threads)
		for (int f = 0; f < fc; f++)
		{
			const int t = omp_get_thread_num();

			for (long int y = 0; y < h;  y++)
			for (long int x = 0; x < wh; x++)
			{
				const int mod = decenter ? ((1 - 2 * (x % 2)) * (1 - 2 * (y % 2))) : 1;
				tempFS[t](x, y) = mod * stack(x, y, f);
			}

			// tempFS[t] is a private scratch buffer; input stack is untouched.
			FFT::inverseFourierTransform2D_cached(tempFS[t], tempRS[t], normalization, false);

			for (long int y = 0; y < h; y++)
			for (long int x = 0; x < w; x++)
			{
				stackOut(x, y, f) = tempRS[t](x, y);
			}
		}
		return;
	}
		
	std::vector<BufferedImage<T>> tempRS(num_threads);
	std::vector<BufferedImage<tComplex<T>>> tempFS(num_threads);
	
	for (int t = 0; t < num_threads; t++)
	{
		tempRS[t] = BufferedImage<T>(w,h);
		tempFS[t] = BufferedImage<tComplex<T>>(wh,h);
	}
	
	#pragma omp parallel for num_threads(num_threads)
	for (int f = 0; f < fc; f++)
	{
		const int t = omp_get_thread_num();
		
		for (long int y = 0; y < h;  y++)
		for (long int x = 0; x < wh; x++)
		{
			const int mod = decenter? ((1 - 2 * (x % 2)) * (1 - 2 * (y % 2))) : 1;
			tempFS[t](x,y) = mod * stack(x,y,f);
		}
				
		FFT::inverseFourierTransform(tempFS[t], tempRS[t], normalization);
		
		for (long int y = 0; y < h; y++)
		for (long int x = 0; x < w; x++)
		{
			stackOut(x,y,f) = tempRS[t](x,y);
		}
	}
}

template <typename T>
BufferedImage<T> NewStackHelper::inverseFourierTransformStack(
		const RawImage<tComplex<T>>& stack, 
		bool center,
		int num_threads,
        FFT::Normalization normalization)
{
	BufferedImage<T> out(2*(stack.xdim - 1), stack.ydim, stack.zdim);
	inverseFourierTransformStack(stack, out, center, num_threads, normalization);
	return out;
}

template <typename T>
void NewStackHelper::shiftStack(
		const RawImage<tComplex<T>>& stack,
		const std::vector<gravis::d2Vector> &pos,
		RawImage<tComplex<T>>& stackOut,
		bool centered,
		int num_threads)
{
	const int wh = stack.xdim;
	const int w = (wh-1)*2;
	const int h = stack.ydim;
	const int fc = stack.zdim;
	
	const int opt_mode = relion_tomo::cpuOptMode();
	if (opt_mode > 0)
	{
		std::atomic<bool> check_failed(false);
		const bool use_omp = (num_threads > 1 && fc > 1 && !omp_in_parallel());

		#pragma omp parallel for num_threads(num_threads) if(use_omp)
		for (int f = 0; f < fc; f++)
		{
			const double tx = centered ? pos[f].x - w / 2 : pos[f].x;
			const double ty = centered ? pos[f].y - h / 2 : pos[f].y;

			const double mx = 2 * PI * tx / (double) w;
			const double my = 2 * PI * ty / (double) h;

			std::vector<double> ex_r(wh), ex_i(wh);
			std::vector<double> ey_r(h), ey_i(h);

			for (int x = 0; x < wh; x++)
			{
				const double px = mx * (double) x;
				ex_r[x] = cos(px);
				ex_i[x] = sin(px);
			}
			for (int y = 0; y < h; y++)
			{
				const double yy = y < h / 2 ? y : y - h;
				const double py = my * yy;
				ey_r[y] = cos(py);
				ey_i[y] = sin(py);
			}

			for (int y = 0; y < h; y++)
			{
				const double cy = ey_r[y];
				const double sy = ey_i[y];
				const double yy = y < h / 2 ? y : y - h;

				for (int x = 0; x < wh; x++)
				{
					const double zr = ex_r[x] * cy - ex_i[x] * sy;
					const double zi = ex_r[x] * sy + ex_i[x] * cy;
					const tComplex<T> z(static_cast<T>(zr), static_cast<T>(zi));
					const tComplex<T> in_val = stack(x, y, f);
					const tComplex<T> out_val = z * in_val;
					stackOut(x, y, f) = out_val;

					if (opt_mode == 2 && !check_failed.load(std::memory_order_relaxed))
					{
						const double phi = mx * (double) x + my * yy;
						const tComplex<T> z_ref(static_cast<T>(cos(phi)), static_cast<T>(sin(phi)));
						const tComplex<T> ref_val = z_ref * in_val;
						const double ref_mag = std::max(
								std::abs(static_cast<double>(ref_val.real)),
								std::abs(static_cast<double>(ref_val.imag)));
						const double lim = 1e-5 * std::max(1.0, ref_mag);
						const double dr = std::abs(static_cast<double>(out_val.real) - static_cast<double>(ref_val.real));
						const double di = std::abs(static_cast<double>(out_val.imag) - static_cast<double>(ref_val.imag));
						if (!(dr <= lim && di <= lim))
						{
							check_failed.store(true, std::memory_order_relaxed);
						}
					}
				}
			}
		}

		if (check_failed.load(std::memory_order_relaxed))
		{
			relion_tomo::reportSelfCheckFailure("NewStackHelper::shiftStack: separable 1D phase self-check failed");
		}
		return;
	}

	#pragma omp parallel for num_threads(num_threads)	
	for (int f = 0; f < fc; f++)
	{
		const double tx = centered? pos[f].x - w/2 : pos[f].x;
		const double ty = centered? pos[f].y - h/2 : pos[f].y;
		
		const double mx = 2 * PI * tx / (double) w;
		const double my = 2 * PI * ty / (double) h;
		
		for (int y = 0; y < h; y++)
		for (int x = 0; x < wh; x++)
		{
			const double xx = x;
			const double yy = y < h/2? y : y - h;
			
			const double phi = mx * xx + my * yy;
			
			tComplex<T> z(cos(phi), sin(phi));
			
			stackOut(x,y,f) = z * stack(x,y,f);
		}
	}
}

#endif
