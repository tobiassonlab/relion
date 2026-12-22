#ifndef TOMO_EXTRACTION_HELPER_H
#define TOMO_EXTRACTION_HELPER_H

#include <src/jaz/gravis/t3Vector.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>
#include <string>
#include <omp.h>

#include <src/jaz/math/fft.h>
#include <src/jaz/image/raw_image.h>
#include <src/jaz/image/interpolation.h>
#include <src/jaz/image/resampling.h>

#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/tomography/tomo_neon_opt.h>

#define EDGE_FALLOFF 5

class TomoExtraction
{
	public:
		
		template <typename T>
		static void extractFrameAt3D_Fourier(
				const RawImage<T>& stack, int f, int s, double bin,
				const Tomogram& tomogram,
				gravis::d3Vector center,
				RawImage<tComplex<T>>& out,
				gravis::d4Matrix& projOut,
				int num_threads = 1,
				bool circle_crop = true,
                FFT::Normalization normalization = FFT::Both);
		
		template <typename T>
		static void extractAt3D_Fourier(
				const RawImage<T>& stack, int s, double bin,
				const Tomogram& tomogram,
				const std::vector<gravis::d3Vector>& trajectory,
				const std::vector<bool>& isVisible,
				RawImage<tComplex<T>>& out,
				std::vector<gravis::d4Matrix>& projOut,
				int num_threads = 1,
				bool circle_crop = true,
                FFT::Normalization normalization = FFT::Both);
		
		template <typename T>
		static void extractAt2D_Fourier(
				const RawImage<T>& stack, int s, double bin,
				const std::vector<gravis::d4Matrix>& projIn,
				const std::vector<gravis::d2Vector>& centers,
				const std::vector<bool>& isVisible,
				RawImage<tComplex<T>>& out,
				std::vector<gravis::d4Matrix>& projOut,
				int num_threads = 1,
				bool circle_crop = true,
                FFT::Normalization normalization = FFT::Both);
		
		template <typename T>
		static void extractAt3D_real(
				const RawImage<T>& stack, int s, double bin,
				const std::vector<gravis::d4Matrix>& projIn,
				const std::vector<bool>& isVisible,
				gravis::d3Vector center,
				RawImage<T>& out,
				std::vector<gravis::d4Matrix>& projOut,
				int num_threads = 1,
				bool circle_crop = true);
		
		template <typename T>
		static void extractAt2D_real(
				const RawImage<T>& stack, int s, double bin,
				const std::vector<gravis::d4Matrix>& projIn,
				const std::vector<gravis::d2Vector>& centers,
				const std::vector<bool>& isVisible,
				RawImage<T>& out,
				std::vector<gravis::d4Matrix>& projOut,
				int num_threads = 1,
				bool circle_crop = true);
		
		template <typename T>
		static void extractSquares(
				const RawImage<T>& stack, 
				int w, int h, 
				const std::vector<gravis::d2Vector>& origins,
				const std::vector<bool>& isVisible,
				RawImage<T>& out,
				bool center,
				int num_threads = 1);

		template <typename T>
		static void cropCircle(
				RawImage<T>& stack,
				double boundary,
				double falloff,
				int num_threads = 1);

		template <typename T>
		static void griddingPreCorrect(
				RawImage<T>& stack,
				double boundary,
				int num_threads = 1);
};

template <typename T>
void TomoExtraction::extractFrameAt3D_Fourier(
		const RawImage<T>& stack, int f, int s, double bin,
		const Tomogram& tomogram,
		gravis::d3Vector center,
		RawImage<tComplex<T>>& out,
		gravis::d4Matrix& projOut,
		int num_threads,
		bool circle_crop,
        FFT::Normalization normalization)
{
	std::vector<gravis::d4Matrix> projVec;
	
	const gravis::d2Vector center2D = tomogram.projectPoint(center, f);

	extractAt2D_Fourier(
		stack.getConstSliceRef(f), s, bin, {tomogram.projectionMatrices[f]},
		{center2D}, {true}, out, projVec, num_threads, circle_crop, normalization);
	
	projOut = projVec[0];
}

template <typename T>
void TomoExtraction::extractAt3D_Fourier(
		const RawImage<T>& stack, int s, double bin,
		const Tomogram& tomogram,
		const std::vector<gravis::d3Vector>& trajectory,
		const std::vector<bool>& isVisible,
		RawImage<tComplex<T>>& out,
		std::vector<gravis::d4Matrix>& projOut,
		int num_threads,
		bool circle_crop,
        FFT::Normalization normalization)
{
	const int fc = tomogram.frameCount;
	std::vector<gravis::d2Vector> centers(fc);
	
	for (int f = 0; f < fc; f++)
	{
		centers[f] = tomogram.projectPoint(trajectory[f], f);
	}
	
	extractAt2D_Fourier(
		stack, s, bin, tomogram.projectionMatrices, centers, isVisible,
		out, projOut, num_threads, circle_crop, normalization);
}

template <typename T>
void TomoExtraction::extractAt2D_Fourier(
		const RawImage<T>& stack, int s, double bin,
		const std::vector<gravis::d4Matrix>& projIn,
		const std::vector<gravis::d2Vector>& centers,
		const std::vector<bool>& isVisible,
		RawImage<tComplex<T>>& out,
		std::vector<gravis::d4Matrix>& projOut,
		int num_threads,
		bool circle_crop,
        FFT::Normalization normalization)
{
	const int sh = s/2 + 1;
	const int fc = stack.zdim;

	const int sb = (int)(s / bin + 0.5);
	const int sbh = sb/2 + 1;
	
	BufferedImage<T> smallStack(s,s,fc);
	projOut.resize(fc);
			
	std::vector<gravis::d2Vector> integralShift(fc);
			
	for (int f = 0; f < fc; f++)
	{
		integralShift[f] = gravis::d2Vector(
				round(centers[f].x) - s/2,
				round(centers[f].y) - s/2);
	}
	
	extractSquares(stack, s, s, integralShift, isVisible, smallStack, false, num_threads);
	
	if (circle_crop) 
	{
		// this includes a mean subtraction!
        cropCircle(smallStack, 0, EDGE_FALLOFF, num_threads);
	}
	
	std::vector<gravis::d2Vector> posInNewImg(fc);
	
	for (int f = 0; f < fc; f++)
	{
		projOut[f] = projIn[f];
		
		projOut[f](0,3) += sb/2 - centers[f].x;
		projOut[f](1,3) += sb/2 - centers[f].y;
		
		posInNewImg[f] = (centers[f] - integralShift[f]) / bin;
	}	
	
	BufferedImage<tComplex<T>> smallStackFS(sh,s,fc);

	NewStackHelper::FourierTransformStack_fast(smallStack, smallStackFS, true, num_threads, normalization);

	if (bin != 1.0)
	{
		smallStackFS = Resampling::FourierCrop_fftwHalfStack(
				smallStackFS, bin, num_threads);

		smallStackFS /= (T) bin;
	}

	NewStackHelper::shiftStack(smallStackFS, posInNewImg, out, true, num_threads);
}

template <typename T>
void TomoExtraction::extractAt3D_real(
        const RawImage<T>& stack, int s, double bin,
		const std::vector<gravis::d4Matrix>& projIn,
		const std::vector<bool>& isVisible,
		gravis::d3Vector center,
		RawImage<T>& out,
		std::vector<gravis::d4Matrix>& projOut,
		int num_threads,
		bool circle_crop)
{
	const int fc = projIn.size();
	std::vector<gravis::d2Vector> centers(fc);
	
	const gravis::d4Vector p(center.x, center.y, center.z, 1.0);
	
	for (int f = 0; f < fc; f++)
	{
		const gravis::d4Vector q = projIn[f] * p;
		centers[f] = gravis::d2Vector(q.x, q.y);
	}
	
	extractAt2D_real(
		stack, s, bin, projIn, centers, isVisible, out, projOut, num_threads, circle_crop);
}

template <typename T>
void TomoExtraction::extractAt2D_real(
		const RawImage<T>& stack, int s, double bin,
		const std::vector<gravis::d4Matrix>& projIn,
		const std::vector<gravis::d2Vector>& centers,
		const std::vector<bool>& isVisible,
		RawImage<T>& out,
		std::vector<gravis::d4Matrix>& projOut,
		int num_threads,
		bool circle_crop)
{
	const int sh = s/2 + 1;
	const int fc = stack.zdim;

	const int sb = (int)(s / bin + 0.5);
	const int sbh = sb/2 + 1;
	
	BufferedImage<T> smallStack(s,s,fc);
	projOut.resize(fc);
			
	std::vector<gravis::d2Vector> integralShift(fc);

	for (int f = 0; f < fc; f++)
	{
		integralShift[f] = gravis::d2Vector(
					round(centers[f].x) - s/2,
					round(centers[f].y) - s/2);
	}
	
	extractSquares(stack, s, s, integralShift, isVisible, smallStack, false, num_threads);
	
	if (circle_crop)
	{
		cropCircle(smallStack, 0, EDGE_FALLOFF, num_threads);
	}
	
	std::vector<gravis::d2Vector> posInNewImg(fc);
	
	for (int f = 0; f < fc; f++)
	{
		projOut[f] = projIn[f];

		projOut[f](0,3) += sb/2 - centers[f].x;
		projOut[f](1,3) += sb/2 - centers[f].y;
		
		posInNewImg[f] = (centers[f] - integralShift[f]) / bin;
	}	

	BufferedImage<tComplex<T>> smallStackFS(sh,s,fc);
	NewStackHelper::FourierTransformStack(smallStack, smallStackFS, true, num_threads);

	if (bin != 1.0)
	{
		smallStackFS = Resampling::FourierCrop_fftwHalfStack(
				smallStackFS, bin, num_threads);

		smallStack = BufferedImage<T>(sb,sb,fc);
	}

	NewStackHelper::shiftStack(smallStackFS, posInNewImg, smallStackFS, true, num_threads);
	NewStackHelper::inverseFourierTransformStack(smallStackFS, smallStack, true, num_threads);
	out.copyFrom(smallStack);
}

template <typename T>
void TomoExtraction::extractSquares(
		const RawImage<T>& stack, 
		int w, int h, 
		const std::vector<gravis::d2Vector>& origins,
		const std::vector<bool>& isVisible,
		RawImage<T>& out,
		bool center,
		int num_threads)
{
	const int w0 = stack.xdim;
	const int h0 = stack.ydim;
	const int fc = stack.zdim;
		
	#pragma omp parallel for num_threads(num_threads)
	for (int f = 0; f < fc; f++)
	{
		if (isVisible[f])
		{
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				int xx = (center? (x + w/2) % w : x) + origins[f].x;
				int yy = (center? (y + h/2) % h : y) + origins[f].y;
				
				if (xx < 0) xx = 0;
				else if (xx >= w0) xx = w0 - 1;
				
				if (yy < 0) yy = 0;
				else if (yy >= h0) yy = h0 - 1;
				
				out(x,y,f) = stack(xx,yy,f);
			}
		}
		else
		{
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				out(x,y,f) = T(0);
			}
		}
	}
}

namespace tomo_extraction_detail
{

struct CropCircleMask
{
	double sumOutside;
	std::vector<int> outsideIndices;
	std::vector<double> weights;
};

struct CropCircleKey
{
	int w;
	int h;
	uint64_t crop_rad_bits;
	uint64_t falloff_bits;

	bool operator==(const CropCircleKey& o) const
	{
		return w == o.w && h == o.h &&
		       crop_rad_bits == o.crop_rad_bits &&
		       falloff_bits == o.falloff_bits;
	}

	bool operator<(const CropCircleKey& o) const
	{
		if (w != o.w) return w < o.w;
		if (h != o.h) return h < o.h;
		if (crop_rad_bits != o.crop_rad_bits) return crop_rad_bits < o.crop_rad_bits;
		return falloff_bits < o.falloff_bits;
	}
};

inline uint64_t doubleToCanonicalBits(double v)
{
	if (v == 0.0) v = 0.0; // normalize -0.0 to +0.0
	uint64_t bits = 0;
	std::memcpy(&bits, &v, sizeof(double));
	return bits;
}

inline std::shared_ptr<const CropCircleMask> getCropCircleMask(
		int w, int h, double crop_rad, double falloff)
{
	const CropCircleKey key{
		w, h,
		doubleToCanonicalBits(crop_rad),
		doubleToCanonicalBits(falloff)
	};

	struct ThreadLocalSlot
	{
		bool valid = false;
		CropCircleKey key{};
		std::shared_ptr<const CropCircleMask> mask;
	};
	thread_local ThreadLocalSlot tl_slot;
	if (tl_slot.valid && tl_slot.key == key)
	{
		return tl_slot.mask;
	}

	static std::mutex cache_mu;
	static std::map<CropCircleKey, std::shared_ptr<const CropCircleMask>> cache;

	{
		std::lock_guard<std::mutex> lk(cache_mu);
		auto it = cache.find(key);
		if (it != cache.end())
		{
			tl_slot.valid = true;
			tl_slot.key = key;
			tl_slot.mask = it->second;
			return it->second;
		}
	}

	std::shared_ptr<CropCircleMask> mask(new CropCircleMask());
	const double mx = w / 2;
	const double my = h / 2;
	const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
	mask->weights.resize(n);
	mask->outsideIndices.reserve(n / 4);

	for (int y = 0; y < h; y++)
	{
		const double yy = y - my;
		const double yy2 = yy * yy;
		const int row_off = y * w;
		for (int x = 0; x < w; x++)
		{
			const double xx = x - mx;
			const double r = sqrt(xx * xx + yy2);
			const int idx = row_off + x;

			if (r > crop_rad)
			{
				mask->outsideIndices.push_back(idx);
			}

			double c;
			if (r < crop_rad - falloff) c = 1.0;
			else if (r < crop_rad) c = 0.5 - 0.5 * cos(PI * (crop_rad - r) / falloff);
			else c = 0.0;

			mask->weights[idx] = c;
		}
	}
	mask->sumOutside = static_cast<double>(mask->outsideIndices.size());

	std::shared_ptr<const CropCircleMask> result = mask;
	{
		std::lock_guard<std::mutex> lk(cache_mu);
		if (cache.size() >= 64)
		{
			cache.clear();
		}
		auto inserted = cache.emplace(key, result);
		result = inserted.first->second;
	}

	tl_slot.valid = true;
	tl_slot.key = key;
	tl_slot.mask = result;
	return result;
}

struct GriddingPreCorrectMask
{
	std::vector<double> weights;
};

struct GriddingPreCorrectKey
{
	int w;
	int h;
	uint64_t crop_rad_bits;

	bool operator==(const GriddingPreCorrectKey& o) const
	{
		return w == o.w && h == o.h && crop_rad_bits == o.crop_rad_bits;
	}

	bool operator<(const GriddingPreCorrectKey& o) const
	{
		if (w != o.w) return w < o.w;
		if (h != o.h) return h < o.h;
		return crop_rad_bits < o.crop_rad_bits;
	}
};

inline std::shared_ptr<const GriddingPreCorrectMask> getGriddingPreCorrectMask(
		int w, int h, double crop_rad)
{
	const GriddingPreCorrectKey key{
		w, h,
		doubleToCanonicalBits(crop_rad)
	};

	struct ThreadLocalSlot
	{
		bool valid = false;
		GriddingPreCorrectKey key{};
		std::shared_ptr<const GriddingPreCorrectMask> mask;
	};
	thread_local ThreadLocalSlot tl_slot;
	if (tl_slot.valid && tl_slot.key == key)
	{
		return tl_slot.mask;
	}

	static std::mutex cache_mu;
	static std::map<GriddingPreCorrectKey, std::shared_ptr<const GriddingPreCorrectMask>> cache;

	{
		std::lock_guard<std::mutex> lk(cache_mu);
		auto it = cache.find(key);
		if (it != cache.end())
		{
			tl_slot.valid = true;
			tl_slot.key = key;
			tl_slot.mask = it->second;
			return it->second;
		}
	}

	std::shared_ptr<GriddingPreCorrectMask> mask(new GriddingPreCorrectMask());
	const double mx = w / 2;
	const double my = h / 2;
	const double eps = 1.0;
	const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
	mask->weights.resize(n);

	for (int y = 0; y < h; y++)
	{
		const double yy = y - my;
		const double yy2 = yy * yy;
		const int row_off = y * w;
		for (int x = 0; x < w; x++)
		{
			const double xx = x - mx;
			const double r = sqrt(xx * xx + yy2);
			double c;
			if (r < eps) c = 1.0;
			else if (r < crop_rad - eps) c = r / sin(PI * r / crop_rad);
			else c = 0.0;
			mask->weights[row_off + x] = c;
		}
	}

	std::shared_ptr<const GriddingPreCorrectMask> result = mask;
	{
		std::lock_guard<std::mutex> lk(cache_mu);
		if (cache.size() >= 64)
		{
			cache.clear();
		}
		auto inserted = cache.emplace(key, result);
		result = inserted.first->second;
	}

	tl_slot.valid = true;
	tl_slot.key = key;
	tl_slot.mask = result;
	return result;
}

} // namespace tomo_extraction_detail

template <typename T>
void TomoExtraction::cropCircle(
		RawImage<T>& stack,
		double boundary,
		double falloff,
		int num_threads)
{
	const int  w = stack.xdim;
	const int  h = stack.ydim;
	const int fc = stack.zdim;
	
	const double mx = w / 2;
	const double my = h / 2;

	const double crop_rad = mx - boundary;

	const int opt_mode = relion_tomo::cpuOptMode();
	if (opt_mode > 0 && w > 0 && h > 0 && fc > 0)
	{
		BufferedImage<T> frame0_orig;
		if (opt_mode == 2)
		{
			frame0_orig.resize(w, h);
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				frame0_orig(x, y) = stack(x, y, 0);
			}
		}

		const std::shared_ptr<const tomo_extraction_detail::CropCircleMask> mask =
				tomo_extraction_detail::getCropCircleMask(w, h, crop_rad, falloff);
		const int* out_idx = mask->outsideIndices.data();
		const size_t n_out = mask->outsideIndices.size();
		const double sumOutside = mask->sumOutside;
		const double* w_ptr = mask->weights.data();
		const size_t slice_elems = static_cast<size_t>(w) * static_cast<size_t>(h);

		const bool use_omp = (num_threads > 1 && fc > 1 && !omp_in_parallel());
		#pragma omp parallel for num_threads(num_threads) if(use_omp)
		for (int f = 0; f < fc; f++)
		{
			T* slice = stack.getData() + static_cast<size_t>(f) * slice_elems;
			double meanOutside = 0.0;
			for (size_t i = 0; i < n_out; i++)
			{
				meanOutside += slice[out_idx[i]];
			}
			if (sumOutside > 0.0) meanOutside /= sumOutside;

			for (size_t i = 0; i < slice_elems; i++)
			{
				slice[i] = w_ptr[i] * (slice[i] - meanOutside);
			}
		}

		if (opt_mode == 2)
		{
			double ref_mean = 0.0;
			double ref_sum = 0.0;
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				const double xx = x - mx;
				const double yy = y - my;
				const double r = sqrt(xx * xx + yy * yy);
				const double c = (r > crop_rad) ? 1.0 : 0.0;
				ref_mean += c * frame0_orig(x, y);
				ref_sum += c;
			}
			if (ref_sum > 0.0) ref_mean /= ref_sum;

			double max_diff = 0.0;
			double max_ref = 0.0;
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				const double xx = x - mx;
				const double yy = y - my;
				const double r = sqrt(xx * xx + yy * yy);
				double c;
				if (r < crop_rad - falloff) c = 1.0;
				else if (r < crop_rad) c = 0.5 - 0.5 * cos(PI * (crop_rad - r) / falloff);
				else c = 0.0;

				const T ref_val = c * (frame0_orig(x, y) - ref_mean);
				const T got_val = stack(x, y, 0);
				const double d = std::abs(static_cast<double>(got_val) - static_cast<double>(ref_val));
				const double rv = std::abs(static_cast<double>(ref_val));
				if (d > max_diff) max_diff = d;
				if (rv > max_ref) max_ref = rv;
			}
			const double lim = 1e-5 * std::max(1.0, max_ref);
			if (!(max_diff <= lim))
			{
				std::ostringstream oss;
				oss << "TomoExtraction::cropCircle: cached radial mask self-check failed (max_diff="
				    << max_diff << ", limit=" << lim << ")";
				relion_tomo::reportSelfCheckFailure(oss.str());
			}
		}
		return;
	}
		
	#pragma omp parallel for num_threads(num_threads)
	for (int f = 0; f < fc; f++)
	{
		double meanOutside = 0.0;
		double sumOutside = 0.0;
		
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			double xx = x - mx;
			double yy = y - my;
			double  r = sqrt(xx*xx + yy*yy);
			
			double c;
			
			if (r > crop_rad) c = 1.0;
			else c = 0.0;

			meanOutside += c * stack(x,y,f);
			sumOutside  += c;
		}
		
		if (sumOutside > 0.0) meanOutside /= sumOutside;
		
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			double xx = x - mx;
			double yy = y - my;
			double  r = sqrt(xx*xx + yy*yy);
			
			double c;
			
			if (r < crop_rad - falloff) c = 1.0;
			else if (r < crop_rad) c = 0.5 - 0.5 * cos(PI * (crop_rad - r) / falloff);
			else c = 0.0;
						
			stack(x,y,f) = c * (stack(x,y,f) - meanOutside);
		}
	}
}

template <typename T>
void TomoExtraction::griddingPreCorrect(
		RawImage<T>& stack,
		double boundary,
		int num_threads)
{
	const int  w = stack.xdim;
	const int  h = stack.ydim;
	const int fc = stack.zdim;

	const double mx = w / 2;
	const double my = h / 2;

	const double crop_rad = mx - boundary;
	const double eps = 1.0;

	static const int subtomo_opt = relion_tomo::parseToggleEnv("RELION_TOMO_SUBTOMO_OPT", 1);
	const int cpu_opt = relion_tomo::cpuOptMode();
	const int opt_mode = (cpu_opt == 0 || subtomo_opt == 0) ? 0 : std::max(cpu_opt, subtomo_opt);

	if (opt_mode > 0 && w > 0 && h > 0 && fc > 0)
	{
		BufferedImage<T> frame0_orig;
		if (opt_mode == 2)
		{
			frame0_orig.resize(w, h);
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				frame0_orig(x, y) = stack(x, y, 0);
			}
		}

		const std::shared_ptr<const tomo_extraction_detail::GriddingPreCorrectMask> mask =
				tomo_extraction_detail::getGriddingPreCorrectMask(w, h, crop_rad);
		const double* w_ptr = mask->weights.data();
		const size_t slice_elems = static_cast<size_t>(w) * static_cast<size_t>(h);

		const bool use_omp = (num_threads > 1 && fc > 1 && !omp_in_parallel());
		#pragma omp parallel for num_threads(num_threads) if(use_omp)
		for (int f = 0; f < fc; f++)
		{
			T* slice = stack.getData() + static_cast<size_t>(f) * slice_elems;
			for (size_t i = 0; i < slice_elems; i++)
			{
				slice[i] *= w_ptr[i];
			}
		}

		if (opt_mode == 2)
		{
			bool all_finite = true;
			double max_diff = 0.0;
			double max_ref = 0.0;
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				const double xx = x - mx;
				const double yy = y - my;
				const double r = sqrt(xx * xx + yy * yy);
				double c;
				if (r < eps) c = 1.0;
				else if (r < crop_rad - eps) c = r / sin(PI * r / crop_rad);
				else c = 0.0;

				const T ref_val = static_cast<T>(frame0_orig(x, y) * c);
				const T got_val = stack(x, y, 0);
				const double gd = static_cast<double>(got_val);
				const double rd = static_cast<double>(ref_val);
				if (!std::isfinite(gd) || !std::isfinite(rd))
				{
					all_finite = false;
					break;
				}
				const double d = std::abs(gd - rd);
				const double rv = std::abs(rd);
				if (d > max_diff) max_diff = d;
				if (rv > max_ref) max_ref = rv;
			}
			const double lim = 1e-5 * std::max(1.0, max_ref);
			if (!all_finite || !(max_diff <= lim))
			{
				std::ostringstream oss;
				oss << "TomoExtraction::griddingPreCorrect: cached radial LUT self-check failed (all_finite="
				    << (all_finite ? 1 : 0) << ", max_diff=" << max_diff << ", limit=" << lim << ")";
				relion_tomo::reportSelfCheckFailure(oss.str());
			}
		}
		return;
	}

	#pragma omp parallel for num_threads(num_threads)
	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			double xx = x - mx;
			double yy = y - my;
			double  r = sqrt(xx*xx + yy*yy);

			double c;

			if (r < eps) c = 1.0;
			else if (r < crop_rad - eps) c = r / sin(PI * r / crop_rad);
			else c = 0.0;

			stack(x,y,f) *= c;
		}
	}
}


#endif
