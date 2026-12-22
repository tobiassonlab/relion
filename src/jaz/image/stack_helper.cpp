#include "stack_helper.h"
#include <src/jaz/tomography/tomo_neon_opt.h>


void NewStackHelper::FourierTransformStack_fast(
		const RawImage<float>& stack,
		RawImage<fComplex>& stackOut,
		bool center,
		int num_threads,
		FFT::Normalization normalization)
{
	const int w = stack.xdim;
	const int h = stack.ydim;
	const int fc = stack.zdim;

	const int wh = w/2 + 1;
	const FFT::Normalization eff_norm = relion_tomo::stockBugCompat() ? FFT::Both : normalization;

	if (relion_tomo::cpuOptMode() > 0)
	{
		if (num_threads <= 1 || fc <= 1 || omp_in_parallel())
		{
			BufferedImage<float> tempRS(w, h);
			BufferedImage<fComplex> tempFS(wh, h);

			for (int f = 0; f < fc; f++)
			{
				for (long int y = 0; y < h; y++)
				for (long int x = 0; x < w; x++)
				{
					tempRS(x, y) = center ? stack((x + w / 2) % w, (y + h / 2) % h, f) : stack(x, y, f);
				}

				FFT::FourierTransform2D_cached(tempRS, tempFS, eff_norm);

				for (long int y = 0; y < h; y++)
				for (long int x = 0; x < wh; x++)
				{
					stackOut(x, y, f) = tempFS(x, y);
				}
			}
			return;
		}

		std::vector<BufferedImage<float>> tempRS(num_threads);
		std::vector<BufferedImage<fComplex>> tempFS(num_threads);

		for (int t = 0; t < num_threads; t++)
		{
			tempRS[t] = BufferedImage<float>(w, h);
			tempFS[t] = BufferedImage<fComplex>(wh, h);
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

			FFT::FourierTransform2D_cached(tempRS[t], tempFS[t], eff_norm);

			for (long int y = 0; y < h; y++)
			for (long int x = 0; x < wh; x++)
			{
				stackOut(x, y, f) = tempFS[t](x, y);
			}
		}
		return;
	}

	std::vector<BufferedImage<float>> tempRS(num_threads);
	std::vector<BufferedImage<fComplex>> tempFS(num_threads);
	std::vector<FFT::FloatPlan> plans(num_threads);

	for (int t = 0; t < num_threads; t++)
	{
		tempRS[t] = BufferedImage<float>(w,h);
		tempFS[t] = BufferedImage<fComplex>(wh,h);
		plans[t] = FFT::FloatPlan(tempRS[t], tempFS[t], FFTW_ESTIMATE);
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

		FFT::FourierTransform(tempRS[t], tempFS[t], plans[t], eff_norm);

		for (long int y = 0; y < h; y++)
		for (long int x = 0; x < wh; x++)
		{
			stackOut(x,y,f) = tempFS[t](x,y);
		}
	}
}

