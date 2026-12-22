#include "reconstruct_tomogram.h"
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/extraction.h>
#include <src/jaz/tomography/reconstruction.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/image/normalization.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/util/log.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <src/jaz/tomography/tomo_mpi_balance.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/jaz/cuda/tomo_reconstruct_tomogram_gpu.h>
#include <src/args.h>
#include <src/backprojector.h>
#include <src/fftw.h>
#include <src/parallel.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <thread>
#include <omp.h>

using namespace gravis;

struct TomoReconTask
{
    int tomoIdx = -1;
    bool doEven = false;
    bool doOdd = false;
};

namespace
{

#ifdef _CUDA_ENABLED
// STA-6 env toggle:
// RELION_TOMO_RECON_TOMO_OPT=0|1|2 (default 1; forced 0 under RELION_STOCK_PARITY=1 or RELION_TOMO_RECON_TOMO_GPU=0)
inline int reconTomoOptMode()
{
    static const int mode = []() {
        if (relion_tomo::reconTomoGpuMode() == 0)
            return 0;
        return relion_tomo::parseToggleEnv("RELION_TOMO_RECON_TOMO_OPT", 1);
    }();
    return mode;
}
#endif

// RELION_TOMO_ASYNC_IO=0|1 (default 1; forced 0 under RELION_STOCK_PARITY=1)
inline int tomoAsyncIoMode()
{
    static const int mode = []() {
        const int v = relion_tomo::parseToggleEnv("RELION_TOMO_ASYNC_IO", 1);
        return (v > 0) ? 1 : 0;
    }();
    return mode;
}

size_t queryAvailableSystemRamBytes()
{
    std::ifstream ifs("/proc/meminfo");
    if (!ifs) return 0;
    std::string line;
    size_t mem_available_kb = 0;
    size_t mem_free_kb = 0;
    size_t buffers_kb = 0;
    size_t cached_kb = 0;
    while (std::getline(ifs, line))
    {
        if (line.compare(0, 13, "MemAvailable:") == 0)
        {
            std::istringstream iss(line.substr(13));
            iss >> mem_available_kb;
            return mem_available_kb * 1024ULL;
        }
        else if (line.compare(0, 8, "MemFree:") == 0)
        {
            std::istringstream iss(line.substr(8));
            iss >> mem_free_kb;
        }
        else if (line.compare(0, 8, "Buffers:") == 0)
        {
            std::istringstream iss(line.substr(8));
            iss >> buffers_kb;
        }
        else if (line.compare(0, 7, "Cached:") == 0)
        {
            std::istringstream iss(line.substr(7));
            iss >> cached_kb;
        }
    }
    return (mem_free_kb + buffers_kb + cached_kb) * 1024ULL;
}

// Zero-copy transfer wrapper for BufferedImage<float> (BufferedImage lacks a move ctor).
struct OwnedFloatVolume
{
    size_t xdim = 0;
    size_t ydim = 0;
    size_t zdim = 0;
    std::vector<float> dataVec;

    static OwnedFloatVolume stealFrom(BufferedImage<float>& img)
    {
        OwnedFloatVolume v;
        v.xdim = img.xdim;
        v.ydim = img.ydim;
        v.zdim = img.zdim;
        v.dataVec.swap(img.dataVec);
        img.data = nullptr;
        img.xdim = 0;
        img.ydim = 0;
        img.zdim = 0;
        return v;
    }

    void write(const std::string& fn, double samplingRate) const
    {
        if (xdim == 0 || ydim == 0 || zdim == 0 || dataVec.empty()) return;
        RawImage<float> view(xdim, ydim, zdim, const_cast<float*>(dataVec.data()));
        view.write(fn, samplingRate);
    }
};

// Strictly depth-1 background writer: always joins prior write before dispatching next write
// (bounded RAM), propagates any exception via std::exception_ptr, and RAII-joins on unwind.
class Depth1AsyncWriter
{
public:
    Depth1AsyncWriter() = default;
    ~Depth1AsyncWriter()
    {
        joinNoThrow();
    }
    Depth1AsyncWriter(const Depth1AsyncWriter&) = delete;
    Depth1AsyncWriter& operator=(const Depth1AsyncWriter&) = delete;

    void wait()
    {
        if (worker_.joinable())
        {
            worker_.join();
        }
        if (error_)
        {
            std::exception_ptr e = error_;
            error_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    void joinNoThrow()
    {
        if (worker_.joinable())
        {
            worker_.join();
        }
    }

    template <typename Fn>
    void submit(Fn&& fn)
    {
        wait();
        error_ = nullptr;
        worker_ = std::thread([this, task = std::forward<Fn>(fn)]() mutable {
            try
            {
                task();
            }
            catch (...)
            {
                error_ = std::current_exception();
            }
        });
    }

private:
    std::thread worker_;
    std::exception_ptr error_;
};

// Depth-1 background tomogram prefetcher using a strictly read-only TomogramSet snapshot.
class Depth1TomogramPrefetcher
{
public:
    Depth1TomogramPrefetcher() = default;
    ~Depth1TomogramPrefetcher()
    {
        cancelAndJoinNoThrow();
    }
    Depth1TomogramPrefetcher(const Depth1TomogramPrefetcher&) = delete;
    Depth1TomogramPrefetcher& operator=(const Depth1TomogramPrefetcher&) = delete;

    bool matches(int tomoIndex, bool loadEven, bool loadOdd) const
    {
        return active_ && target_idx_ == tomoIndex &&
               target_even_ == loadEven && target_odd_ == loadOdd;
    }

    bool active() const { return active_; }

    void start(
        const TomogramSet& roTomogramSet,
        int tomoIndex,
        bool loadEven,
        bool loadOdd,
        int w0,
        int h0,
        int d0)
    {
        cancelAndJoinNoThrow();
        target_idx_ = tomoIndex;
        target_even_ = loadEven;
        target_odd_ = loadOdd;
        result_.reset();
        error_ = nullptr;
        active_ = true;

        worker_ = std::thread([this, &roTomogramSet, tomoIndex, loadEven, loadOdd, w0, h0, d0]() {
            try
            {
                std::unique_ptr<Tomogram> loaded(new Tomogram(
                    roTomogramSet.loadTomogram(tomoIndex, true, loadEven, loadOdd, w0, h0, d0)));
                result_ = std::move(loaded);
            }
            catch (...)
            {
                error_ = std::current_exception();
            }
        });
    }

    std::unique_ptr<Tomogram> take()
    {
        if (worker_.joinable())
        {
            worker_.join();
        }
        active_ = false;
        target_idx_ = -1;
        if (error_)
        {
            std::exception_ptr e = error_;
            error_ = nullptr;
            result_.reset();
            std::rethrow_exception(e);
        }
        return std::move(result_);
    }

    void cancelAndJoinNoThrow()
    {
        if (worker_.joinable())
        {
            worker_.join();
        }
        active_ = false;
        target_idx_ = -1;
        result_.reset();
        error_ = nullptr;
    }

private:
    std::thread worker_;
    std::unique_ptr<Tomogram> result_;
    std::exception_ptr error_;
    bool active_ = false;
    int target_idx_ = -1;
    bool target_even_ = false;
    bool target_odd_ = false;
};

} // anonymous namespace

struct TomoAsyncIoContext
{
    bool use_async_write = false;
    bool use_async_prefetch = false;
    std::unique_ptr<TomogramSet> roTomogramSet;
    Depth1TomogramPrefetcher prefetcher;
    Depth1AsyncWriter writer;

    ~TomoAsyncIoContext()
    {
        prefetcher.cancelAndJoinNoThrow();
        writer.joinNoThrow();
    }

    void abortCleanup()
    {
        prefetcher.cancelAndJoinNoThrow();
        writer.joinNoThrow();
    }

    void finish()
    {
        prefetcher.cancelAndJoinNoThrow();
        writer.wait();
    }

    void maybeStartPrefetch(
        const TomoReconTask* nextTask,
        int cur_w,
        int cur_h,
        int w0,
        int h0,
        int d0)
    {
        if (!use_async_prefetch || !roTomogramSet || nextTask == nullptr || nextTask->tomoIdx < 0)
            return;
        if (cur_w <= 0 || cur_h <= 0)
            return;

        const size_t frame_elems = static_cast<size_t>(cur_w) * static_cast<size_t>(cur_h);
        const size_t frame_bytes = frame_elems * sizeof(float);
        const int next_fc = std::max(1, roTomogramSet->getFrameCount(nextTask->tomoIdx));
        if (frame_bytes == 0 || static_cast<size_t>(next_fc) > (std::numeric_limits<size_t>::max() / 4ULL) / frame_bytes)
            return;

        const size_t est_stack_bytes = frame_bytes * static_cast<size_t>(next_fc);
        const size_t avail_ram = queryAvailableSystemRamBytes();
        if (avail_ram > 3ULL * est_stack_bytes)
        {
            prefetcher.start(*roTomogramSet, nextTask->tomoIdx, nextTask->doEven, nextTask->doOdd, w0, h0, d0);
        }
    }
};

namespace
{

#ifdef _CUDA_ENABLED
std::vector<relion_tomo::TomoReconProj2x4> packProj2x4(const std::vector<d4Matrix>& projAct)
{
    std::vector<relion_tomo::TomoReconProj2x4> out(projAct.size());
    for (size_t f = 0; f < projAct.size(); f++)
    {
        const d4Matrix& P = projAct[f];
        out[f].r00 = P(0, 0); out[f].r01 = P(0, 1); out[f].r02 = P(0, 2); out[f].r03 = P(0, 3);
        out[f].r10 = P(1, 0); out[f].r11 = P(1, 1); out[f].r12 = P(1, 2); out[f].r13 = P(1, 3);
    }
    return out;
}

std::vector<relion_tomo::TomoReconCtfParams> packCtfParams(const std::vector<CTF>& ctfs, int fc)
{
    std::vector<relion_tomo::TomoReconCtfParams> out(static_cast<size_t>(fc));
    for (int f = 0; f < fc; f++)
    {
        const CTF& ctf = ctfs[f];
        relion_tomo::TomoReconCtfParams& p = out[static_cast<size_t>(f)];
        p.K1 = ctf.getK1();
        p.K2 = ctf.getK2();
        p.K3 = ctf.getK3();
        p.K5 = ctf.getK5();
        p.Axx = ctf.getAxx();
        p.Axy = ctf.getAxy();
        p.Ayy = ctf.getAyy();
        p.scale = ctf.scale;
        bool hasMag = false;
        RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
        ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);
        p.has_mag = hasMag ? 1 : 0;
        p._pad = 0;
        p.m00 = m00; p.m01 = m01; p.m10 = m10; p.m11 = m11;
    }
    return out;
}

std::vector<int> pickSelfCheckZSlices(int nx, int ny, int nz)
{
    std::vector<int> slices;
    if (nz <= 0) return slices;
    const size_t total_voxels =
        static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
    if (total_voxels <= 16777216ULL || nz <= 8)
    {
        slices.reserve(static_cast<size_t>(nz));
        for (int z = 0; z < nz; z++) slices.push_back(z);
    }
    else
    {
        const int n_samples = 8;
        slices.reserve(n_samples);
        for (int i = 0; i < n_samples; i++)
        {
            const int z = static_cast<int>((static_cast<long long>(i) * (nz - 1)) / (n_samples - 1));
            if (slices.empty() || slices.back() != z) slices.push_back(z);
        }
    }
    return slices;
}

bool isVoxelNearImageBoundary(
    int x, int y, int z,
    int sx, int sy,
    const std::vector<d4Matrix>& projAct,
    const d3Vector& orig,
    double spacing_act)
{
    const d4Vector pw(
        orig.x + x * spacing_act,
        orig.y + y * spacing_act,
        orig.z + z * spacing_act,
        1.0);
    const double sxd = static_cast<double>(sx);
    const double syd = static_cast<double>(sy);
    for (size_t f = 0; f < projAct.size(); f++)
    {
        const d4Vector pi = projAct[f] * pw;
        if (std::fabs(pi.x) < 1e-7 || std::fabs(pi.x - sxd) < 1e-7 ||
            std::fabs(pi.y) < 1e-7 || std::fabs(pi.y - syd) < 1e-7)
        {
            return true;
        }
    }
    return false;
}

void selfCheckBackprojectGpuVsCpu(
    const char* label,
    const RawImage<float>& stack,
    const std::vector<d4Matrix>& projAct,
    const BufferedImage<float>& gpu_vol,
    const d3Vector& orig,
    double spacing_act,
    double taperFalloff,
    double taperDist,
    int n_threads)
{
    const int nx = gpu_vol.xdim;
    const int ny = gpu_vol.ydim;
    const int nz = gpu_vol.zdim;
    const std::vector<int> z_slices = pickSelfCheckZSlices(nx, ny, nz);

    double max_abs_diff = 0.0;
    double max_ref = 0.0;
    bool all_finite = true;

    BufferedImage<float> cpu_slice(nx, ny, 1);

    for (size_t si = 0; si < z_slices.size() && all_finite; si++)
    {
        const int z_s = z_slices[si];
        cpu_slice.fill(0.f);
        RealSpaceBackprojection::backproject(
            stack, projAct, cpu_slice, n_threads,
            d3Vector(orig.x, orig.y, orig.z + z_s * spacing_act),
            spacing_act, RealSpaceBackprojection::Linear, taperFalloff, taperDist);

        for (int y = 0; y < ny && all_finite; y++)
        {
            for (int x = 0; x < nx; x++)
            {
                const double vg = static_cast<double>(gpu_vol(x, y, z_s));
                const double vc = static_cast<double>(cpu_slice(x, y, 0));
                if (!std::isfinite(vg) || !std::isfinite(vc))
                {
                    all_finite = false;
                    break;
                }
                const double a_ref = std::fabs(vc);
                if (a_ref > max_ref) max_ref = a_ref;
                const double diff = std::fabs(vg - vc);
                if (diff > max_abs_diff)
                {
                    if (diff > 1e-4 * std::max(1.0, a_ref) &&
                        isVoxelNearImageBoundary(x, y, z_s, stack.xdim, stack.ydim, projAct, orig, spacing_act))
                    {
                        continue;
                    }
                    max_abs_diff = diff;
                }
            }
        }
    }

    const double max_rel_err = max_abs_diff / std::max(1.0, max_ref);
    if (!all_finite || !(max_rel_err <= 1e-4))
    {
        REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU self-check (" << label
            << ") FAILED: all_finite=" << (all_finite ? 1 : 0)
            << ", max_abs_diff=" << max_abs_diff
            << ", max_ref=" << max_ref
            << ", max_rel_err=" << max_rel_err
            << " (limit 1e-4)");
    }
}

void selfCheckBackprojectPsfGpuVsCpu(
    const std::vector<d4Matrix>& projAct,
    const BufferedImage<float>& gpu_psf,
    double spacing_act,
    int n_threads)
{
    const int nx = gpu_psf.xdim;
    const int ny = gpu_psf.ydim;
    const int nz = gpu_psf.zdim;
    const int fc = static_cast<int>(projAct.size());
    const std::vector<int> z_slices = pickSelfCheckZSlices(nx, ny, nz);

    std::vector<d2Vector> originProj(static_cast<size_t>(fc));
    for (int f = 0; f < fc; f++)
    {
        const d4Vector orig4 = projAct[f] * d4Vector(nx / 2, ny / 2, nz / 2, 1.0);
        originProj[static_cast<size_t>(f)] = d2Vector(orig4.x, orig4.y);
    }

    double max_abs_diff = 0.0;
    double max_ref = 0.0;
    bool all_finite = true;
    BufferedImage<float> cpu_slice(nx, ny, 1);

    for (size_t si = 0; si < z_slices.size() && all_finite; si++)
    {
        const int z_s = z_slices[si];

        #pragma omp parallel for num_threads(n_threads)
        for (int y = 0; y < ny; y++)
        {
            for (int x = 0; x < nx; x++)
            {
                double sum = 0.0;
                const d4Vector pw(x, y, z_s, 1.0);
                for (int f = 0; f < fc; f++)
                {
                    const d4Vector pi = projAct[f] * pw;
                    const double dx = (pi.x - originProj[static_cast<size_t>(f)].x) * spacing_act;
                    const double dy = (pi.y - originProj[static_cast<size_t>(f)].y) * spacing_act;
                    sum += Interpolation::linearXYkernel(dx, dy);
                }
                cpu_slice(x, y, 0) = static_cast<float>(sum);
            }
        }

        for (int y = 0; y < ny && all_finite; y++)
        {
            for (int x = 0; x < nx; x++)
            {
                const double vg = static_cast<double>(gpu_psf(x, y, z_s));
                const double vc = static_cast<double>(cpu_slice(x, y, 0));
                if (!std::isfinite(vg) || !std::isfinite(vc))
                {
                    all_finite = false;
                    break;
                }
                const double a_ref = std::fabs(vc);
                if (a_ref > max_ref) max_ref = a_ref;
                const double diff = std::fabs(vg - vc);
                if (diff > max_abs_diff) max_abs_diff = diff;
            }
        }
    }

    const double max_rel_err = max_abs_diff / std::max(1.0, max_ref);
    if (!all_finite || !(max_rel_err <= 1e-4))
    {
        REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU self-check (backprojectPsf) FAILED: "
            << "all_finite=" << (all_finite ? 1 : 0)
            << ", max_abs_diff=" << max_abs_diff
            << ", max_ref=" << max_ref
            << ", max_rel_err=" << max_rel_err
            << " (limit 1e-4)");
    }
}

void selfCheckFloatVolumeGpuVsCpu(
    const char* label,
    const BufferedImage<float>& gpu_vol,
    const BufferedImage<float>& cpu_vol,
    double tol)
{
    if (gpu_vol.xdim != cpu_vol.xdim || gpu_vol.ydim != cpu_vol.ydim || gpu_vol.zdim != cpu_vol.zdim)
    {
        REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU self-check (" << label << "): shape mismatch");
    }

    const size_t n_elems = gpu_vol.getSize();
    double max_abs_diff = 0.0;
    double max_ref = 0.0;
    bool all_finite = true;

    for (size_t i = 0; i < n_elems; i++)
    {
        const double vg = static_cast<double>(gpu_vol.data[i]);
        const double vc = static_cast<double>(cpu_vol.data[i]);
        if (!std::isfinite(vg) || !std::isfinite(vc))
        {
            all_finite = false;
            break;
        }
        const double a_ref = std::fabs(vc);
        if (a_ref > max_ref) max_ref = a_ref;
        const double diff = std::fabs(vg - vc);
        if (diff > max_abs_diff) max_abs_diff = diff;
    }

    const double max_rel_err = max_abs_diff / std::max(1.0, max_ref);
    if (!all_finite || !(max_rel_err <= tol))
    {
        REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU self-check (" << label
            << ") FAILED: all_finite=" << (all_finite ? 1 : 0)
            << ", max_abs_diff=" << max_abs_diff
            << ", max_ref=" << max_ref
            << ", max_rel_err=" << max_rel_err
            << " (limit " << tol << ")");
    }
}

std::vector<int> pickSampledFrames(int fc)
{
    std::vector<int> frames;
    if (fc <= 0) return frames;
    frames.push_back(0);
    if (fc > 2) frames.push_back(fc / 2);
    if (fc > 1 && frames.back() != fc - 1) frames.push_back(fc - 1);
    return frames;
}

void selfCheckZeroDcAndResample2DGpuVsCpu(
    const BufferedImage<float>& raw_stack,
    bool zeroDC,
    bool do_resample,
    bool FourierCrop,
    double spacing_act,
    const std::vector<int>& sample_frames,
    const std::vector<BufferedImage<float>>& gpu_frames)
{
    const int w = raw_stack.xdim;
    const int h = raw_stack.ydim;
    const char* label = FourierCrop ? "zeroDC+FourierCrop" : "zeroDC+downsampleFilt2D";
    for (size_t i = 0; i < sample_frames.size(); i++)
    {
        const int fi = sample_frames[i];
        BufferedImage<float> cpu_in(w, h, 1);
        const size_t slice_elems = static_cast<size_t>(w) * static_cast<size_t>(h);
        std::memcpy(cpu_in.data, raw_stack.data + static_cast<size_t>(fi) * slice_elems, slice_elems * sizeof(float));
        if (zeroDC)
        {
            Normalization::zeroDC_stack(cpu_in, 1);
        }
        BufferedImage<float> cpu_out;
        if (do_resample)
        {
            if (FourierCrop)
            {
                cpu_out = Resampling::FourierCrop_fullStack(cpu_in, spacing_act, 1, true);
            }
            else
            {
                cpu_out = Resampling::downsampleFiltStack_2D_full(cpu_in, spacing_act, 1);
            }
        }
        else
        {
            cpu_out = cpu_in;
        }
        selfCheckFloatVolumeGpuVsCpu(label, gpu_frames[i], cpu_out, 1e-4);
    }
}
#endif // _CUDA_ENABLED

} // anonymous namespace

double ReconstructSnrOptimisation::gradAndValue(const std::vector<double> &x, std::vector<double> &gradDest) const
{
    int size = x.size();
    if (size != ctf2.size()) REPORT_ERROR("ReconstructSnrOptimisation ERROR: input x has incorrect size!");
    if (size != gradDest.size()) REPORT_ERROR("ReconstructSnrOptimisation ERROR: input gradDest has incorrect size!");

    // Optimisation target:
    // F(A) = 1/2 *|| C^2A - X||^2 +lamda/2 ||DA||^2
    // with
    //     ( 1  0  0  0)
    // D = (-1  1  0  0)
    //     ( 0 -1  1  0)
    //     ( 0  0 -1  1)
    //
    // Then gradient:
    // Delta F(A) = C^2 * ( C^2 A - X) * lambda * D^T * D * A
    //
    // and
    //           ( 2 -1  0  0)
    // D ^T * D= (-1  2 -1  0)
    //           ( 0 -1  2 -1)
    //           ( 0  0 -1  2)

    /* Old, slow code for readability of the algorithm...
    // Convert input vector to Matrix1D
    Matrix1D<double> xx(size);
    for (int i = 0; i < size; i++) VEC_ELEM(xx, i) = x[i];

    // Calculate the current value of the target function
    Matrix1D<double> Dy = D * xx;
    Matrix1D<double> diff = ctf2 * xx - snr;
    double value = diff.sum2() + (lambda / 2.) * Dy.sum2();

    // Calculate the gradient
    Matrix1D<double> grad = ctf2 * diff + lambda * D.transpose() * D * xx;

    // Convert output Matrix1D grad to vector
    for (int i = 0; i < size; i++) gradDest[i] = VEC_ELEM(grad, i);
    */

    // Much faster to act on the vectors only
    std::vector<double> myGrad(size);
    RFLOAT sumDy2 = 0., mydiff, diff2 = 0, myDtDx;
    for (long int i = 0; i < size; i++)
    {
        RFLOAT elem = x[i];
        if (i-1 >= 0) elem -=  x[i-1];
        sumDy2 += elem*elem;
        mydiff = ctf2[i] * x[i] - snr[i];
        diff2 += mydiff * mydiff;

        myDtDx = (i == size-1) ? x[i] : 2*x[i];
        if (i-1 >= 0)  myDtDx -= x[i-1];
        if (i+1 < size) myDtDx -= x[i+1];

        // set gradient
        gradDest[i] = ctf2[i] * mydiff + lambda * myDtDx;
    }

    return diff2 + (lambda / 2.) * sumDy2;

}

void TomoBackprojectProgram::readParameters(int argc, char *argv[])
{
	IOParser parser;

	parser.setCommandLine(argc, argv);

	optimisationSet.read(
		parser,
		true,             // optimisation set
		false,   false,   // particles
		true,    true,    // tomograms
		false,   false,   // trajectories
		false,   false,   // manifolds
		false,   false);  // reference

	int gen_section = parser.addSection("General options");

	tomoName = parser.getOption("--tn", "Tomogram name", "*");
	outFn = parser.getOption("--o", "Output filename (or output directory in case of reconstructing multiple tomograms)");
 	do_even_odd_tomograms = parser.checkOption("--generate_split_tomograms", "Reconstruct tomograms from even/odd movie frames or tilt image index for denoising");
    do_only_unfinished = parser.checkOption("--only_do_unfinished", "Only reconstruct those tomograms that haven't finished yet");

    w = textToInteger(parser.getOption("--w", "Width"));
	h = textToInteger(parser.getOption("--h", "Height" ));
	d = textToInteger(parser.getOption("--d", "Thickness"));

    spacing = textToDouble(parser.getOption("--bin", "Binning", "1.0"));
    angpix_spacing = textToDouble(parser.getOption("--binned_angpix", "OR: desired pixel size after binning", "-1"));

    tiltAngleOffset = textToDouble(parser.getOption("--tiltangle_offset", "Offset applied to all tilt angles (in deg)", "0"));
    BfactorPerElectronDose = textToDouble(parser.getOption("--bfactor_per_edose", "B-factor dose-weighting per electron/A^2 dose (default is use Niko's model)", "0"));
    n_threads = textToInteger(parser.getOption("--j", "Number of threads", "1"));

    int wbp_section = parser.addSection("Weighted backprojection options");
    applyWeight = !parser.checkOption("--no_weight", "Do not perform weighting in Fourier space using a Wiener filter");
	applyPreWeight = parser.checkOption("--pre_weight", "Pre-weight the 2D slices prior to backprojection");
    FourierCrop = parser.checkOption("--Fc", "Downsample the 2D images by Fourier cropping");
    SNR = textToDouble(parser.getOption("--SNR", "SNR assumed by the Wiener filter", "10"));
	applyCtf = parser.checkOption("--ctf", "Perform CTF correction");
    doWiener = !parser.checkOption("--skip_wiener", "Do multiply images with CTF, but don't divide by CTF^2 in Wiener filter");
    if (!doWiener) applyCtf = true;

    zeroDC = !parser.checkOption("--keep_mean", "Do not zero the DC component of each frame");
    taperDist = textToDouble(parser.getOption("--td", "Tapering distance", "0.0"));
    taperFalloff = textToDouble(parser.getOption("--tf", "Tapering falloff", "0.0"));

    // SHWS & Aburt 19Jul2022: use zero-origins from relion-4.1 onwards....
    x0 = textToDouble(parser.getOption("--x0", "X origin", "0.0"));
    y0 = textToDouble(parser.getOption("--y0", "Y origin", "0.0"));
    z0 = textToDouble(parser.getOption("--z0", "Z origin", "0.0"));


    int fourier_section = parser.addSection("Fourier inversion options");
    fourierInversion = parser.checkOption("--fourier", "Use a Fourier-inversion reconstruction algorithm");
    fourierWienerFilter = !parser.checkOption("--skip_fourier_wiener", "Only CTF-premultiplication will be performed, but Wiener-type division is skipped");
    lambda = textToDouble(parser.getOption("--lambda", "Regularisation constant for CTF-correction of the SNRs in the Fourier-inversion algorithm", "10"));
    ctf_intact_first_peak = parser.checkOption("--ctf_intact_first_peak", "Leave CTFs intact until first peak");

    int proj_section = parser.addSection("2D projection options");

    do_2dproj = parser.checkOption("--do_proj", "Use this to also generate 2D projection of the entire tomogram along the Z-axis");
    centre_2dproj = textToInteger(parser.getOption("--centre_proj", "Central Z-slice for 2D projection (in tomogram pixels from the middle)", "0"));
    thickness_2dproj = textToInteger(parser.getOption("--thickness_proj", "Thickness of the 2D projection (in tomogram pixels)", "10"));

    int gpu_section = parser.addSection("GPU options");
    do_gpu = parser.checkOption("--gpu", "Use available GPU resources for tomogram reconstruction (optional device ids: \"\", \"0\", \"0:1\")");
    gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
    double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation", "0"));
    if (!std::isfinite(raw_free_gpu_mb) || raw_free_gpu_mb < 0.0 || raw_free_gpu_mb > 1e12)
        REPORT_ERROR("Invalid --free_gpu_memory value.");
    min_free_gpu_bytes = static_cast<size_t>(raw_free_gpu_mb * 1024.0 * 1024.0);

	Log::readParams(parser);

	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}
	
	if (applyPreWeight)
	{
		applyWeight = false;
	}

	ZIO::ensureParentDir(outFn);
}
void TomoBackprojectProgram::configureGpuDevice(int rank, int size, bool verbose)
{
    mpi_rank = rank;
    mpi_size = size;
    gpu_active = false;
    gpu_dev_id = -1;

    if (!do_gpu) return;

    const int gpu_mode = relion_tomo::reconTomoGpuMode();
    if (gpu_mode == 0)
    {
        if (verbose)
        {
            std::cout << " + GPU acceleration disabled via RELION_TOMO_RECON_TOMO_GPU=0 / RELION_STOCK_PARITY; running on CPU." << std::endl;
        }
        return;
    }

#ifndef _CUDA_ENABLED
    if (verbose)
    {
        std::cerr << " + WARNING: RELION was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
    }
    return;
#else
    std::string norm_gpu_ids = gpu_ids;
    if (norm_gpu_ids == "default" || norm_gpu_ids.rfind("--", 0) == 0)
    {
        norm_gpu_ids.clear();
    }
    const int dev = relion_tomo::selectTomoGpuDevice(
        norm_gpu_ids, rank, size, "relion_tomo_reconstruct_tomogram", verbose);
    if (dev < 0)
    {
        if (verbose)
        {
            std::cerr << " + WARNING: No usable CUDA devices found for --gpu; falling back to CPU." << std::endl;
        }
        return;
    }
    gpu_dev_id = dev;
    gpu_active = true;
#endif
}

void TomoBackprojectProgram::initialise(bool verbose)
{
    relionInitCpuThreading(n_threads);
    configureGpuDevice(mpi_rank, mpi_size, verbose);

    if (!tomogramSet.read(optimisationSet.tomograms))
        REPORT_ERROR("ERROR: there was a problem reading the tomogram set");

    tomoIndexTodo.clear();

    // If we do a tilt angle offset, apply to all tomograms to prevent trouble with MPI parallelisation
    if (fabs(tiltAngleOffset) > 0.)
    {
        for (int idx = 0; idx < tomogramSet.size(); idx++)
        {
            tomogramSet.applyTiltAngleOffset(idx, tiltAngleOffset);
        }
    }

    if (tomoName == "*")
    {
        do_multiple = true;

        for (int idx = 0; idx < tomogramSet.size(); idx++)
        {
            if (do_only_unfinished && exists(getOutputFileName(idx,false,false)))
                continue;
            tomoIndexTodo.push_back(idx);

        }

        if (outFn[outFn.size()-1] != '/') outFn += '/';
        FileName fn_dir = outFn + "tomograms/";

    }
    else
    {
        int myidx = tomogramSet.getTomogramIndex(tomoName);
        if (myidx < 0) REPORT_ERROR("ERROR: cannot find specific tomogram name \"" + tomoName + "\" in the input star file");
        tomoIndexTodo.push_back(myidx);
        do_multiple = false;
    }

    if (verbose)
    {
        std::cout << " + Reconstructing " << tomoIndexTodo.size() << " tomograms: " << std::endl;
        for (int idx = 0; idx < tomoIndexTodo.size(); idx++)
        {
            std::cout << "  - " << tomogramSet.getTomogramName(tomoIndexTodo[idx]) << std::endl;
        }
        if (fabs(tiltAngleOffset) > 0.)
        {
            std::cout << " + Applying a tilt angle offset of " << tiltAngleOffset << " degrees" << std::endl;
        }

        if (fourierInversion)
        {
            std::cout << " + Using a Fourier-inversion reconstruction algorithm " << std::endl;
            if (fourierWienerFilter) std::cout << "   - with a Wiener-filter correction for the CTFs " << std::endl;
            else std::cout << "   - with only CTF-premultiplication of the tilt series images (for subsequent subtomogram extraction) " << std::endl;
        }
        else
        {
            std::cout << " + Using a real-space back-projection algorithm " << std::endl;
            std::cout << "   - applyWeight= " << applyWeight << std::endl;
            std::cout << "   - applyPreWeight= " << applyPreWeight << std::endl;
            std::cout << "   - FourierCrop= " << FourierCrop << std::endl;
            std::cout << "   - applyCtf= " << applyCtf << std::endl;
            std::cout << "   - doWiener= " << doWiener << " with SNR= " << SNR << std::endl;
        }
        if (do_2dproj)
        {
            std::cout << " + Also making 2D projections of the tomograms " << std::endl;
            std::cout << "    - centered at " << centre_2dproj << " tomogram pixels from the centre of the tomogram" << std::endl;
            std::cout << "    - and a thickness of " << thickness_2dproj << " tomogram pixels" << std::endl;
        }

    }

}

void TomoBackprojectProgram::run(int rank, int size)
{
    if (do_gpu && (rank != mpi_rank || size != mpi_size))
    {
        configureGpuDevice(rank, size, rank == 0);
    }

    const int async_io_mode = tomoAsyncIoMode();

    auto runStaticTaskList = [&](const std::vector<int>& myTomoIds, bool show_progress)
    {
        const int nr_todo = static_cast<int>(myTomoIds.size());
        std::vector<TomoReconTask> tasks;
        tasks.reserve(static_cast<size_t>(nr_todo) * (do_even_odd_tomograms && !fourierInversion ? 2ULL : 1ULL));
        for (int idx = 0; idx < nr_todo; idx++)
        {
            const int t = myTomoIds[static_cast<size_t>(idx)];
            if (fourierInversion)
            {
                tasks.push_back(TomoReconTask{t, false, false});
            }
            else if (do_even_odd_tomograms)
            {
                tasks.push_back(TomoReconTask{t, true, false});
                tasks.push_back(TomoReconTask{t, false, true});
            }
            else
            {
                tasks.push_back(TomoReconTask{t, false, false});
            }
        }

        TomoAsyncIoContext asyncCtx;
        asyncCtx.use_async_write = (async_io_mode > 0 && tasks.size() > 1);
        asyncCtx.use_async_prefetch = (async_io_mode > 0 && tasks.size() > 1 && !(fourierInversion && fourierWienerFilter));
        if (asyncCtx.use_async_prefetch)
        {
            asyncCtx.roTomogramSet.reset(new TomogramSet(tomogramSet));
        }

        int barstep = 1;
        if (show_progress && nr_todo > 0)
        {
            init_progress_bar(nr_todo);
            barstep = XMIPP_MAX(1, nr_todo / 60);
        }

        const size_t n_tasks = tasks.size();
        int completed_tomos = 0;
        int last_reported = 0;
        for (size_t ti = 0; ti < n_tasks; ti++)
        {
            // Abort through the pipeline_control system (use MPI_Abort under MPI so sibling ranks never hang!)
            if (pipeline_control_check_abort_job())
            {
                asyncCtx.abortCleanup();
                int mpi_on = 0;
                MPI_Initialized(&mpi_on);
                if (size > 1 && mpi_on)
                {
                    MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
                }
                exit(RELION_EXIT_ABORTED);
            }

            const TomoReconTask& cur = tasks[ti];
            const TomoReconTask* next = (ti + 1 < n_tasks) ? &tasks[ti + 1] : nullptr;

            if (fourierInversion)
            {
                reconstructOneTomogramFourierImpl(cur.tomoIdx, &asyncCtx, next);
            }
            else
            {
                reconstructOneTomogramImpl(cur.tomoIdx, cur.doEven, cur.doOdd, &asyncCtx, next);
            }

            const bool finished_tomo = fourierInversion || !do_even_odd_tomograms || cur.doOdd;
            if (finished_tomo)
            {
                completed_tomos++;
                if (show_progress && nr_todo > 0)
                {
                    const int disp = (nr_todo > 1) ? std::min(completed_tomos, nr_todo - 1) : completed_tomos;
                    if (disp > last_reported && (disp - last_reported >= barstep || last_reported == 0))
                    {
                        last_reported = disp;
                        progress_bar(disp);
                    }
                }
            }
        }

        // Wait for any in-flight depth-1 async write (propagates write exceptions before MPI_Barrier / writeOutput)
        asyncCtx.finish();

        if (show_progress && nr_todo > 0) progress_bar(nr_todo);
    };

    int mpi_inited = 0;
    MPI_Initialized(&mpi_inited);
    const int balance_mode = (size > 1 && mpi_inited) ? relion_tomo::tomoMpiBalanceMode() : 0;

    if (balance_mode == 0)
    {
        long my_first_idx, my_last_idx;
        divide_equally(tomoIndexTodo.size(), size, rank , my_first_idx, my_last_idx);

        if (rank == 0)
        {
            std::cout << " + Reconstructing ... " << std::endl;
        }

        std::vector<int> myTomoIds;
        if (my_last_idx >= my_first_idx)
        {
            myTomoIds.reserve(static_cast<size_t>(my_last_idx - my_first_idx + 1));
            for (long idx = my_first_idx; idx <= my_last_idx; idx++)
            {
                myTomoIds.push_back(static_cast<int>(tomoIndexTodo[idx]));
            }
        }

        runStaticTaskList(myTomoIds, rank == 0);
        return;
    }

    // Broadcast rank 0's tomoIndexTodo list so all MPI ranks share an identical worklist
    // even if --only_do_unfinished encountered filesystem metadata lag across ranks.
    int n_todo = (rank == 0) ? static_cast<int>(tomoIndexTodo.size()) : 0;
    MPI_Bcast(&n_todo, 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<int> todoIds(static_cast<size_t>(n_todo), 0);
    if (rank == 0)
    {
        for (int i = 0; i < n_todo; i++)
        {
            todoIds[static_cast<size_t>(i)] = static_cast<int>(tomoIndexTodo[static_cast<size_t>(i)]);
        }
    }
    if (n_todo > 0)
    {
        MPI_Bcast(todoIds.data(), n_todo, MPI_INT, 0, MPI_COMM_WORLD);
    }

    std::vector<relion_tomo::WeightedWorkItem> workItems;
    workItems.reserve(static_cast<size_t>(n_todo));
    uint64_t totalWeight = 0ULL;
    for (int t : todoIds)
    {
        const uint64_t w = static_cast<uint64_t>(std::max(1, tomogramSet.getFrameCount(t)));
        workItems.push_back(relion_tomo::WeightedWorkItem{t, w});
        totalWeight += w;
    }

    if (balance_mode == 2)
    {
        std::vector<uint64_t> bucketWeights;
        std::vector<std::vector<int>> buckets =
                relion_tomo::partitionWeightedLpt(workItems, size, &bucketWeights);

        if (rank == 0)
        {
            relion_tomo::logMpiLptBalanceDiagnostic(
                    "relion_tomo_reconstruct_tomogram_mpi",
                    buckets, bucketWeights, workItems.size(), totalWeight);
            std::cout << " + Reconstructing ... " << std::endl;
        }

        const std::vector<int>& myBucket = buckets[static_cast<size_t>(rank)];
        runStaticTaskList(myBucket, rank == 0);

        relion_tomo::verifyMpiTodoExactOnce(
                todoIds, myBucket, tomogramSet.size(),
                "relion_tomo_reconstruct_tomogram_mpi", MPI_COMM_WORLD, rank == 0);
    }
    else
    {
        relion_tomo::TomoMpiWorkQueue queue(workItems, MPI_COMM_WORLD);
        const int nodeTodo = static_cast<int>(queue.nodeItemCount());
        int barstep = 1;

        if (rank == 0)
        {
            std::cout << " + Using dynamic MPI work-stealing (Weighted LPT) across " << size
                      << " ranks (" << workItems.size() << " todo tomograms, "
                      << queue.numNodes() << " node(s))." << std::endl;
            std::cout << " + Reconstructing ... " << std::endl;
            if (nodeTodo > 0)
            {
                init_progress_bar(nodeTodo);
                barstep = XMIPP_MAX(1, nodeTodo / 60);
            }
        }

        TomoAsyncIoContext asyncCtx;
        const bool multi_work = (nodeTodo > 1) || (!fourierInversion && do_even_odd_tomograms && nodeTodo >= 1);
        asyncCtx.use_async_write = (async_io_mode > 0 && multi_work);
        asyncCtx.use_async_prefetch = (async_io_mode > 0 && !fourierInversion && do_even_odd_tomograms && nodeTodo >= 1);
        if (asyncCtx.use_async_prefetch)
        {
            asyncCtx.roTomogramSet.reset(new TomogramSet(tomogramSet));
        }

        int t = -1;
        int q_idx = 0;
        int last_reported = 0;
        while (queue.next(t, &q_idx))
        {
            if (pipeline_control_check_abort_job())
            {
                asyncCtx.abortCleanup();
                if (size > 1 && mpi_inited)
                {
                    MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
                }
                exit(RELION_EXIT_ABORTED);
            }

            if (fourierInversion)
            {
                reconstructOneTomogramFourierImpl(t, &asyncCtx, nullptr);
            }
            else if (do_even_odd_tomograms)
            {
                const TomoReconTask oddTask{t, false, true};
                reconstructOneTomogramImpl(t, true, false, &asyncCtx, &oddTask);

                if (pipeline_control_check_abort_job())
                {
                    asyncCtx.abortCleanup();
                    if (size > 1 && mpi_inited)
                    {
                        MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
                    }
                    exit(RELION_EXIT_ABORTED);
                }
                reconstructOneTomogramImpl(t, false, true, &asyncCtx, nullptr);
            }
            else
            {
                reconstructOneTomogramImpl(t, false, false, &asyncCtx, nullptr);
            }

            if (rank == 0 && nodeTodo > 0)
            {
                const int cap = (nodeTodo > 1) ? (nodeTodo - 1) : nodeTodo;
                const int prog = std::min(cap, q_idx + 1);
                if (prog > last_reported && (prog - last_reported >= barstep || last_reported == 0))
                {
                    last_reported = prog;
                    progress_bar(prog);
                }
            }
        }

        asyncCtx.finish();

        if (rank == 0 && nodeTodo > 0) progress_bar(nodeTodo);

        queue.close();
    }
}


void TomoBackprojectProgram::writeOutput(bool do_all_metadata)
{
    // If we were doing multiple tomograms, then also write the updated tomograms.star.
    if (do_multiple)
    {
        // for MPI program
        if (do_all_metadata) setMetaDataAllTomograms();

        tomogramSet.write(outFn + "tomograms.star");

        std::cout << " Written out: " << outFn << "tomograms.star" << std::endl;

    }
    else if (fabs(tiltAngleOffset) > 0.)
    {
        // Also write out the modified metadata file
        int idx=tomoIndexTodo[0];
        FileName fn_star;
        tomogramSet.globalTable.getValue(EMDL_TOMO_TILT_SERIES_STARFILE, fn_star, idx);
        FileName fn_newstar = getOutputFileWithNewUniqueDate(fn_star, outFn);
        tomogramSet.tomogramTables[idx].write(fn_newstar);

    }

}

void TomoBackprojectProgram::initialiseCtfScaleFactors(int tomoIndex, Tomogram &tomogram)
{
    // Skip initialisation of scale factor if it is already present in the tilt series star file
    if (tomogramSet.tomogramTables[tomoIndex].containsLabel(EMDL_CTF_SCALEFACTOR))
    {
        // Keep centralCTFs[f].scale synchronized if tomogram was prefetched from a read-only snapshot.
        const int fc = tomogram.frameCount;
        for (int f = 0; f < fc; f++)
        {
            tomogram.centralCTFs[f].scale =
                tomogramSet.tomogramTables[tomoIndex].getDouble(EMDL_CTF_SCALEFACTOR, f);
        }
        return;
    }

    const int fc = tomogram.frameCount;
    for (int f = 0; f < fc; f++)
    {
        RFLOAT ytilt;
        tomogramSet.tomogramTables[tomoIndex].getValueSafely(EMDL_TOMO_YTILT, ytilt, f);
        RFLOAT scale = cos(DEG2RAD(ytilt));
        tomogramSet.tomogramTables[tomoIndex].setValue(EMDL_CTF_SCALEFACTOR, scale, f);
        tomogram.centralCTFs[f].scale = scale;
    }
}

MultidimArray<RFLOAT>  TomoBackprojectProgram::getCtfCorrectedSNR(const MultidimArray<RFLOAT> &FSC, const MultidimArray<RFLOAT> &Fctf, double lambda, int verb)
{

    MultidimArray<RFLOAT> myCTF, oriSNR, corrSNR;
    myCTF.resize(FSC);
    oriSNR.resize(FSC);
    corrSNR.resize(FSC);
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(FSC)
    {
        // Avoid negative FSCs!
        RFLOAT myFSC = XMIPP_MAX(0.0001, DIRECT_MULTIDIM_ELEM(FSC, n) );
        // This line is because SNR is for sum of two halves
        RFLOAT FSCp = sqrt(2. * myFSC / (1. + myFSC));
        // Convert FSC to (CTF^2-affected) SNR
        if (FSCp > 0.999) DIRECT_MULTIDIM_ELEM(oriSNR, n) = 999.;
        else DIRECT_MULTIDIM_ELEM(oriSNR, n) = FSCp / (1. - FSCp);
        DIRECT_MULTIDIM_ELEM(myCTF, n) = DIRECT_A2D_ELEM(Fctf, 0, n);
    }

    // Now correct the SNR for the CTF^2 factor, but cannot divide by zeros, so do a regularised optimisation that imposes smoothness on SNRs
    ReconstructSnrOptimisation problem(myCTF, oriSNR, lambda);

    // Ignore the spatial frequencies until the first peak in the CTF: just divide SNR by CTF^2 for those in the block below this one
    // Because SNRs can be very high here, they can mess up the optimisation below, just set all values before first peak to the SNR at first_peak
    int first_peak = problem.getFirstPeak();

    std::vector<double> initial(XSIZE(oriSNR));
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(oriSNR)
    {
        if (first_peak < XSIZE(oriSNR) &&  n < first_peak)
            initial[n] = DIRECT_MULTIDIM_ELEM(oriSNR, first_peak);
        else
            initial[n] = DIRECT_MULTIDIM_ELEM(oriSNR, n);
    }
    std::vector<double> newSNR= LBFGS::optimize(initial, problem, false, 100, 1e-7, 1e-6);

    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(corrSNR)
    {
        if (n < first_peak)
        {
            if (DIRECT_MULTIDIM_ELEM(myCTF, n) < 0.00001)
            {
                REPORT_ERROR("TomoBackprojectProgram::getCtfCorrectedSNR ERROR: zero CTF before reaching first peak. Did you set Amplitude contrast to a non-zero value? Are the images perhaps over-focus?");
            }
            DIRECT_MULTIDIM_ELEM(corrSNR, n) = DIRECT_MULTIDIM_ELEM(oriSNR, n) / (DIRECT_MULTIDIM_ELEM(myCTF, n) * DIRECT_MULTIDIM_ELEM(myCTF, n));
        }
        else
        {
            DIRECT_MULTIDIM_ELEM(corrSNR, n) = newSNR[n];
        }
    }

    if (verb > 0)
    {
        std::cout << "# shell corrSNR newSNR oriSNR corrSNR*CTF^2 oriSNR*CTF^2 CTF^2 FSC" << std::endl;
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(corrSNR)
        {
            std::cout << n
                      << " " << DIRECT_MULTIDIM_ELEM(corrSNR, n)
                      << " " << newSNR[n]
                      << " " << DIRECT_MULTIDIM_ELEM(oriSNR, n)
                      << " " << DIRECT_MULTIDIM_ELEM(corrSNR, n) * DIRECT_MULTIDIM_ELEM(myCTF, n) * DIRECT_MULTIDIM_ELEM(myCTF, n)
                      << " " << DIRECT_MULTIDIM_ELEM(oriSNR, n) * DIRECT_MULTIDIM_ELEM(myCTF, n) * DIRECT_MULTIDIM_ELEM(myCTF, n)
                      << " " << DIRECT_MULTIDIM_ELEM(myCTF, n) * DIRECT_MULTIDIM_ELEM(myCTF, n)
                      << " " << DIRECT_MULTIDIM_ELEM(FSC, n)
                      << std::endl;
        }
    }

    return corrSNR;
}

void TomoBackprojectProgram::reconstructOneTomogramFourier(int tomoIndex)
{
    reconstructOneTomogramFourierImpl(tomoIndex, nullptr, nullptr);
}

void TomoBackprojectProgram::reconstructOneTomogramFourierImpl(
    int tomoIndex,
    TomoAsyncIoContext* asyncCtx,
    const TomoReconTask* nextTask)
{
    std::unique_ptr<Tomogram> tomogram1Ptr;
    Tomogram tomogram2;

    if (fourierWienerFilter)
    {
        if (asyncCtx != nullptr && asyncCtx->prefetcher.active())
            asyncCtx->prefetcher.cancelAndJoinNoThrow();
        tomogram1Ptr.reset(new Tomogram(tomogramSet.loadTomogram(tomoIndex, true, true, false, w, h, d)));
        tomogram2 = tomogramSet.loadTomogram(tomoIndex, true, false, true, w, h, d);
    }
    else
    {
        if (asyncCtx != nullptr && asyncCtx->prefetcher.matches(tomoIndex, false, false))
        {
            tomogram1Ptr = asyncCtx->prefetcher.take();
        }
        else
        {
            if (asyncCtx != nullptr && asyncCtx->prefetcher.active())
                asyncCtx->prefetcher.cancelAndJoinNoThrow();
            tomogram1Ptr.reset(new Tomogram(tomogramSet.loadTomogram(tomoIndex, true, false, false, w, h, d)));
        }
        if (asyncCtx != nullptr && nextTask != nullptr)
        {
            asyncCtx->maybeStartPrefetch(nextTask, tomogram1Ptr->stack.xdim, tomogram1Ptr->stack.ydim, w, h, d);
        }
    }
    Tomogram& tomogram1 = *tomogram1Ptr;
    MetaDataTable& m = tomogramSet.tomogramTables[tomoIndex];

    if (!tomogram1.hasMatrices) REPORT_ERROR("ERROR; tomograms do not have tilt series alignment parameters to calculate projectionMatrices!");

	const int fc = tomogram1.frameCount;

    BufferedImage<float> stackAct;

    // Make sure to make all images squared before using FFTs
    int square_box = (tomogram1.stack.xdim == tomogram1.stack.ydim) ? tomogram1.stack.xdim : XMIPP_MAX(tomogram1.stack.xdim, tomogram1.stack.ydim);

    RFLOAT extra_box = 0.2 * square_box;
    square_box += extra_box;
    if (square_box%2 != 0) square_box++;

    double pixelSizeAct = tomogramSet.getTiltSeriesPixelSize(tomoIndex);
    int new_box = square_box;
    double angpix_act = (angpix_spacing > 0.) ? angpix_spacing : pixelSizeAct;
    double spacing_act = spacing;
    if (angpix_spacing > 0.)
    {
        // downscale to new pixel size
        new_box = ROUND(square_box * (pixelSizeAct / angpix_spacing));
        new_box -= new_box % 2; //make even in case it is not already
        if (new_box <= 0)
            REPORT_ERROR("ReconstructTomogramProgram::reconstructOneTomogramFourier: requested binned_angpix results in box size <= 0.");

        const double real_angpix_spacing = square_box * pixelSizeAct / new_box;
        if (fabs(real_angpix_spacing - angpix_spacing) / angpix_spacing > 0.001)
            std::cerr << "WARNING: Although the requested pixel size is " << angpix_spacing << " A/px, the actual pixel size will be " << real_angpix_spacing << " A/px due to rounding of the box size to an even number. The latter value is set to the image header. You can overwrite the header pixel size by --force_header_angpix." << std::endl;

        angpix_act = real_angpix_spacing;
        spacing_act = angpix_act / pixelSizeAct;
    }
    tomogramSet.globalTable.setValue(EMDL_TOMO_TOMOGRAM_BINNING, spacing_act, tomoIndex);

    relionInitCpuThreading(n_threads);

    BackProjector BP = BackProjector(new_box, 3,
                                     "C1", TRILINEAR, 1.,
                                     10, 0, 1.9, 15, 2, true);
	BP.initZeros();

    #pragma omp parallel num_threads(n_threads)
    {
    FourierTransformer transformer;

    #pragma omp for
    for (int f = 0; f < fc; f++)
    {
        CTF ctf = tomogram1.centralCTFs[f];
        // Don't use CTF scale factors, as we will measure SNRs using the FSC, and without the Wiener filter we will use doseWeights
        ctf.scale = 1.0;
        // Skip any frames that are over-focused, as first-peak calculations below will be invalid. These frames are probably bad anyway....
        if (ctf.DeltafU < 100. || ctf.DeltafV < 100.)
            continue;

        // Get shifts and angles
        RFLOAT xtilt, ytilt, zrot, xshift_angst, yshift_angst;
        tomogram1.getProjectionAnglesFromMatrix(f, tomogram1.projectionMatrices[f], xtilt, ytilt, zrot, xshift_angst, yshift_angst);

        // Also get the 3D transformation matrix for the backprojection
        const Matrix2D<RFLOAT> A(3, 3);
        for (int row = 0; row < 3; row++)
            for (int col = 0; col < 3; col++)
                MAT_ELEM(A, row, col) = tomogram1.projectionMatrices[f](row, col);

        int nr_halves = (fourierWienerFilter) ? 2 : 1;
        MultidimArray<Complex> FT1, FT2;
        MultidimArray<RFLOAT> frame;
        for (int ihalf = 0; ihalf < nr_halves; ihalf++)
        {

            frame.resize(tomogram1.stack.ydim, tomogram1.stack.xdim);
            // Get frame from Jasenko's stack
            if (ihalf == 0)
            {
                for (long int y = 0; y < tomogram1.stack.ydim; y++)
                    for (long int x = 0; x < tomogram1.stack.xdim; x++)
                        DIRECT_A2D_ELEM(frame, y, x) = tomogram1.stack(x, y, f);
            }
            else
            {
                for (long int y = 0; y < tomogram2.stack.ydim; y++)
                    for (long int x = 0; x < tomogram2.stack.xdim; x++)
                        DIRECT_A2D_ELEM(frame, y, x) = tomogram2.stack(x, y, f);
            }

            // Make square (plus factor 1.4 padding)
            frame.setXmippOrigin();
            frame.window(FIRST_XMIPP_INDEX(square_box), FIRST_XMIPP_INDEX(square_box),
                          LAST_XMIPP_INDEX(square_box), LAST_XMIPP_INDEX(square_box));

            // Mirror the image back out into the padding area to prevent low-resolution artifacts
            int first_x = FIRST_XMIPP_INDEX(tomogram1.stack.xdim);
            int last_x = LAST_XMIPP_INDEX(tomogram1.stack.xdim);
            int first_y = FIRST_XMIPP_INDEX(tomogram1.stack.ydim);
            int last_y = LAST_XMIPP_INDEX(tomogram1.stack.ydim);
            FOR_ALL_ELEMENTS_IN_ARRAY2D(frame)
            {

                // Check whether I need to mirror in the rotated corners from the other side
                int jp = j, ip = i;
                bool do_change = false;
                if (j < first_x)
                {
                    jp = 2 * first_x - j;
                    do_change = true;
                }
                else if (j > last_x)
                {
                    jp = 2 * last_x - j;
                    do_change = true;
                }
                if (i < first_y)
                {
                    ip = 2 * first_y - i;
                    do_change = true;
                }
                else if (i > last_y)
                {
                    ip = 2 * last_y - i;
                    do_change = true;
                }
                if (do_change)
                {
                    A2D_ELEM(frame, i, j) = A2D_ELEM(frame, ip, jp);
                }

            }

            // Downscale
            if (new_box != square_box) resizeMap(frame, new_box);

            //Image<RFLOAT> It;
            //It()=frame;
            //It.write(outFn + "rec_frame"+ integerToString(f)+".mrc");

            // FT and get SNRs
            // Plan creation/destruction inside FourierTransformer is protected by critical(FourierTransformer_fftw_plan)
            if (ihalf == 0) transformer.FourierTransform(frame, FT1);
            else transformer.FourierTransform(frame, FT2);
        }

        MultidimArray<RFLOAT> FSC, SNR;
        if (fourierWienerFilter)
        {
            getFSC(FT1, FT2, FSC);

            // Now that we have the FSC, sum the two halves together
            FT1 += FT2;
        }

        // Center and shift
        CenterFFTbySign(FT1);
        shiftImageInFourierTransform(FT1, FT1, XSIZE(frame), -xshift_angst / angpix_act, -yshift_angst / angpix_act);

        // Get CTF
        MultidimArray<RFLOAT>  Fctf;
        Fctf.resize(YSIZE(FT1), XSIZE(FT1));
        ctf.getFftwImage(Fctf, new_box, new_box, angpix_act, false, false, ctf_intact_first_peak, false);

        //Image<RFLOAT> Ictf;
        //Ictf()=Fctf;
        //Ictf.write(outFn + "rec_Ictf_frame"+ integerToString(f)+".mrc");

        // Calculate the CTF-corrected SNR from the FSC
        if (fourierWienerFilter)
        {
            // Wiener filter-type correction
            SNR = getCtfCorrectedSNR(FSC, Fctf, lambda, 0);
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(FT1)
            {
                long int idx = XMIPP_MIN(ROUND(sqrt(ip*ip + jp*jp)), XSIZE(SNR)-1);
                // Wiener filter = Sum(CTF*SNR*X) / (Sum(CTF^2*SNR) + 1.)
                DIRECT_A2D_ELEM(FT1, i, j)  *= DIRECT_MULTIDIM_ELEM(SNR, idx) * DIRECT_A2D_ELEM(Fctf, i, j);
                DIRECT_A2D_ELEM(Fctf, i, j) *= DIRECT_MULTIDIM_ELEM(SNR, idx) * DIRECT_A2D_ELEM(Fctf, i, j);
            }
        }
        else
        {

            // Premultiply with the CTF
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(FT1)
            {
                DIRECT_A2D_ELEM(FT1, i, j)  *= DIRECT_A2D_ELEM(Fctf, i, j);
                DIRECT_A2D_ELEM(Fctf, i, j) = 1.;
            }
        }

        #pragma omp critical
        {
            BP.set2DFourierTransform(FT1, A, &Fctf);
        };

    } // end for loop over frames
    } // end parallel region

    std::shared_ptr<Image<RFLOAT>> volPtr(new Image<RFLOAT>());
    Image<RFLOAT>& vol = *volPtr;
    vol().resize(new_box, new_box, new_box);
    vol().setXmippOrigin();
    MultidimArray<RFLOAT> tau2(new_box);
    tau2.initConstant(1.);

#ifdef _CUDA_ENABLED
    if (gpu_active)
    {
        const int gpu_mode = relion_tomo::reconTomoGpuMode();
        BP.reconstruct(vol(), 0, fourierWienerFilter, tau2,
                       1., 1., -1, false, NULL,
                       true, gpu_dev_id, min_free_gpu_bytes);

        if (gpu_mode == 2)
        {
            MultidimArray<RFLOAT> vol_cpu;
            BP.reconstruct(vol_cpu, 0, fourierWienerFilter, tau2,
                           1., 1., -1, false, NULL,
                           false, 0, 0);

            if (!vol().sameShape(vol_cpu))
            {
                REPORT_ERROR("relion_tomo_reconstruct_tomogram GPU self-check (Fourier): shape mismatch vs CPU");
            }

            double max_abs_diff = 0.0;
            double max_ref = 0.0;
            bool all_finite = true;
            const long int n_elems = NZYXSIZE(vol());
            const RFLOAT* p_gpu = MULTIDIM_ARRAY(vol());
            const RFLOAT* p_cpu = MULTIDIM_ARRAY(vol_cpu);

            for (long int n = 0; n < n_elems; n++)
            {
                const double vg = static_cast<double>(p_gpu[n]);
                const double vc = static_cast<double>(p_cpu[n]);
                if (!std::isfinite(vg) || !std::isfinite(vc))
                {
                    all_finite = false;
                    break;
                }
                const double a_ref = std::fabs(vc);
                if (a_ref > max_ref) max_ref = a_ref;
                const double diff = std::fabs(vg - vc);
                if (diff > max_abs_diff) max_abs_diff = diff;
            }

            const double max_rel_err = max_abs_diff / std::max(1.0, max_ref);
            if (!all_finite || !(max_rel_err <= 1e-10))
            {
                REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU self-check (Fourier) FAILED: "
                    << "all_finite=" << (all_finite ? 1 : 0)
                    << ", max_abs_diff=" << max_abs_diff
                    << ", max_ref=" << max_ref
                    << ", max_rel_err=" << max_rel_err
                    << " (limit 1e-10)");
            }
        }
    }
    else
#endif
    {
        BP.reconstruct(vol(), 0, fourierWienerFilter, tau2);
    }
    if (!do_multiple) Log::print("Writing output");

    vol().window(FIRST_XMIPP_INDEX(d/spacing_act), FIRST_XMIPP_INDEX(h/spacing_act), FIRST_XMIPP_INDEX(w/spacing_act),
                 LAST_XMIPP_INDEX(d/spacing_act), LAST_XMIPP_INDEX(h/spacing_act), LAST_XMIPP_INDEX(w/spacing_act), 0.);

    vol.setSamplingRateInHeader(angpix_act);
    FileName fn_vol = getOutputFileName(tomoIndex, false, false, false);

    // Also add the tomogram sizes and name to the tomogramSet
    tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_X, w, tomoIndex);
    tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_Y, h, tomoIndex);
    tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_Z, d, tomoIndex);
    tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME, fn_vol, tomoIndex);

    BufferedImage<float> proj;
    FileName fn_proj;
    if (do_2dproj)
    {
        const int w1 = w / spacing_act + 0.5;
        const int h1 = h / spacing_act + 0.5;
        proj.resize(w1, h1);
        proj.fill(0.f);
        int minz = vol().zdim/2 + centre_2dproj - thickness_2dproj/2;
        int maxz = vol().zdim/2 + centre_2dproj + thickness_2dproj/2;
        for (int z = 0; z < vol().zdim; z++)
        {
            if (z >= minz && z <= maxz)
            {
                for (int y = 0; y < vol().ydim; y++)
                    for (int x = 0; x < vol().xdim; x++)
                        proj(x, y) += DIRECT_A3D_ELEM(vol(), z, y, x);
            }
        }
        fn_proj = getOutputFileName(tomoIndex, false, false, true);
        tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_PROJ2D_FILE_NAME, fn_proj, tomoIndex);
    }

    if (asyncCtx != nullptr && asyncCtx->use_async_write)
    {
        OwnedFloatVolume owned_proj = do_2dproj ? OwnedFloatVolume::stealFrom(proj) : OwnedFloatVolume{};
        const bool write_proj = do_2dproj;
        const double proj_angpix = angpix_act;
        asyncCtx->writer.submit(
            [v_ptr = std::move(volPtr), v_proj = std::move(owned_proj),
             fn_vol, fn_proj, write_proj, proj_angpix]()
            {
                v_ptr->write(fn_vol);
                if (write_proj)
                {
                    v_proj.write(fn_proj, proj_angpix);
                }
            });
    }
    else
    {
        vol.write(fn_vol);
        if (do_2dproj)
        {
            proj.write(fn_proj, angpix_act);
        }
    }

}

void TomoBackprojectProgram::reconstructOneTomogram(int tomoIndex, bool doEven, bool doOdd)
{
    reconstructOneTomogramImpl(tomoIndex, doEven, doOdd, nullptr, nullptr);
}

void TomoBackprojectProgram::reconstructOneTomogramImpl(
    int tomoIndex,
    bool doEven,
    bool doOdd,
    TomoAsyncIoContext* asyncCtx,
    const TomoReconTask* nextTask)
{
    std::unique_ptr<Tomogram> tomogramPtr;
    if (asyncCtx != nullptr && asyncCtx->prefetcher.matches(tomoIndex, doEven, doOdd))
    {
        tomogramPtr = asyncCtx->prefetcher.take();
    }
    else
    {
        if (asyncCtx != nullptr && asyncCtx->prefetcher.active())
            asyncCtx->prefetcher.cancelAndJoinNoThrow();
        tomogramPtr.reset(new Tomogram(
            tomogramSet.loadTomogram(tomoIndex, true, doEven, doOdd, w, h, d)));
    }
    Tomogram& tomogram = *tomogramPtr;

    // Initialise CTF scale factors to cosine(tilt) if they're not present yet (strictly on main thread)
    initialiseCtfScaleFactors(tomoIndex, tomogram);

    // Overlap loading the next tomogram/half with current reconstruction when RAM permits
    if (asyncCtx != nullptr && nextTask != nullptr)
    {
        asyncCtx->maybeStartPrefetch(nextTask, tomogram.stack.xdim, tomogram.stack.ydim, w, h, d);
    }

	const int fc = tomogram.frameCount;

	BufferedImage<float> stackAct;
	std::vector<d4Matrix> projAct(fc);

	double pixelSizeAct = tomogramSet.getTiltSeriesPixelSize(tomoIndex);
	double spacing_act = spacing;

    if (angpix_spacing > 0.)
    {
        spacing_act = angpix_spacing / pixelSizeAct;
    }

    if (!tomogram.hasMatrices) REPORT_ERROR("ERROR; tomograms do not have tilt series alignment parameters to calculate projectionMatrices!");

    const int w1 = w / spacing_act + 0.5;
	const int h1 = h / spacing_act + 0.5;
	const int t1 = d / spacing_act;

	bool do_resample = false;
	if (std::abs(spacing_act - 1.0) < 1e-2)
	{
		projAct = tomogram.projectionMatrices;
	}
	else
	{
		for (int f = 0; f < fc; f++)
		{
			projAct[f] = tomogram.projectionMatrices[f] / spacing_act;
			projAct[f](3,3) = 1.0;
		}
		
		if (std::abs(spacing_act - 1.0) > 1e-2)
		{
			do_resample = true;
			if (!do_multiple) Log::print("Resampling image stack");
			pixelSizeAct *= spacing_act;
            tomogramSet.globalTable.setValue(EMDL_TOMO_TOMOGRAM_BINNING, spacing_act, tomoIndex);
		}
	}

	int w_stackAct = tomogram.stack.xdim;
	int h_stackAct = tomogram.stack.ydim;
	if (do_resample)
	{
		relion_tomo::tomoResample2DOutputDims(
			tomogram.stack.xdim, tomogram.stack.ydim,
			true, spacing_act, true, w_stackAct, h_stackAct);
	}

	const bool do_wiener_stage = (applyWeight || applyCtf) && doWiener;
	bool stage1_done_on_gpu = false;
	bool ctf_already_done = false;
	bool resident_pipeline_done = false;
	bool resident_wiener_done = false;
	BufferedImage<float> out(w1, h1, t1);
	BufferedImage<float> psfStack;
	BufferedImage<float> psf_from_resident;
	d3Vector orig(x0, y0, z0);

#ifdef _CUDA_ENABLED
	relion_tomo::TomoReconGpuSession gpu_session;
	const int gpu_mode = gpu_active ? relion_tomo::reconTomoGpuMode() : 0;
	const int opt_mode = gpu_active ? reconTomoOptMode() : 0;
	const bool use_gpu_opt = (gpu_active && opt_mode > 0 && fc > 0);
	const bool do_selfcheck_opt = (use_gpu_opt && (opt_mode == 2 || gpu_mode == 2));
	const bool do_selfcheck_gpu = (gpu_active && (gpu_mode == 2 || opt_mode == 2));
	const bool can_chain_resident = (use_gpu_opt && !applyPreWeight);
	const bool need_psf_stack_gpu = applyCtf && (doWiener || do_selfcheck_gpu);

	if (use_gpu_opt && w_stackAct > 0 && h_stackAct > 0)
	{
		std::string fail_reason;
		if (can_chain_resident)
		{
			stage1_done_on_gpu = gpu_session.runZeroDcAndResample2DResident(
				tomogram.stack.data,
				tomogram.stack.xdim,
				tomogram.stack.ydim,
				fc,
				zeroDC,
				do_resample,
				FourierCrop,
				spacing_act,
				true,
				w_stackAct,
				h_stackAct,
				need_psf_stack_gpu,
				gpu_dev_id,
				min_free_gpu_bytes,
				&fail_reason);
		}

		if (!stage1_done_on_gpu)
		{
			stackAct.resize(w_stackAct, h_stackAct, fc);
			std::string staged_fail;
			stage1_done_on_gpu = relion_tomo::tomoGpuZeroDcAndResample2D(
				tomogram.stack.data,
				tomogram.stack.xdim,
				tomogram.stack.ydim,
				fc,
				zeroDC,
				do_resample,
				FourierCrop,
				spacing_act,
				true,
				stackAct.data,
				w_stackAct,
				h_stackAct,
				gpu_dev_id,
				min_free_gpu_bytes,
				&staged_fail);

			if (!stage1_done_on_gpu)
			{
				std::vector<float>().swap(stackAct.dataVec);
				stackAct.data = nullptr;
				stackAct.xdim = 0;
				stackAct.ydim = 0;
				stackAct.zdim = 0;
				if (!do_multiple || mpi_rank == 0)
				{
					std::cerr << " + WARNING: GPU zeroDC+resample2D fallback to CPU (" << staged_fail << ")" << std::endl;
				}
			}
		}

		if (stage1_done_on_gpu && do_selfcheck_opt)
		{
			const std::vector<int> sample_frames = pickSampledFrames(fc);
			std::vector<BufferedImage<float>> gpu_frames;
			gpu_frames.reserve(sample_frames.size());
			for (int fi : sample_frames)
			{
				BufferedImage<float> gf(w_stackAct, h_stackAct, 1);
				if (gpu_session.hasResidentStack())
				{
					if (!gpu_session.copyStackFrameToHost(fi, gf.data))
					{
						REPORT_ERROR("relion_tomo_reconstruct_tomogram GPU self-check: failed to read back resident frame");
					}
				}
				else
				{
					gf.getSliceRef(0).copyFrom(stackAct.getSliceRef(fi));
				}
				gpu_frames.push_back(std::move(gf));
			}
			selfCheckZeroDcAndResample2DGpuVsCpu(
				tomogram.stack, zeroDC, do_resample, FourierCrop, spacing_act,
				sample_frames, gpu_frames);
		}
	}
#endif

	if (!stage1_done_on_gpu)
	{
		if (zeroDC) Normalization::zeroDC_stack(tomogram.stack, n_threads);
		if (do_resample)
		{
			if (FourierCrop)
			{
				stackAct = Resampling::FourierCrop_fullStack(
						tomogram.stack, spacing_act, n_threads, true);
			}
			else
			{
				stackAct = Resampling::downsampleFiltStack_2D_full(
						tomogram.stack, spacing_act, n_threads);
			}
		}
		else
		{
			stackAct = tomogram.stack;
		}
		w_stackAct = stackAct.xdim;
		h_stackAct = stackAct.ydim;
	}

	// Release original full-resolution stack immediately after resampling/copying into stackAct / GPU
	std::vector<float>().swap(tomogram.stack.dataVec);
	tomogram.stack.data = nullptr;
	tomogram.stack.xdim = 0;
	tomogram.stack.ydim = 0;
	tomogram.stack.zdim = 0;

	const int wh_stackAct = w_stackAct / 2 + 1;

#ifdef _CUDA_ENABLED
	// GPU-resident pipeline chaining: applyCtf -> backproject -> PSF -> 3D Wiener with zero
	// unnecessary D2H -> H2D round-trips whenever VRAM fits (<= 65% live free VRAM).
	if (gpu_session.hasResidentStack())
	{
		if (applyCtf)
		{
			std::vector<int> check_frames;
			std::vector<BufferedImage<float>> saved_frames;
			if (do_selfcheck_gpu && fc > 0)
			{
				check_frames = pickSampledFrames(fc);
				saved_frames.reserve(check_frames.size());
				for (int fi : check_frames)
				{
					BufferedImage<float> cp(w_stackAct, h_stackAct);
					if (!gpu_session.copyStackFrameToHost(fi, cp.data))
					{
						REPORT_ERROR("relion_tomo_reconstruct_tomogram GPU self-check: failed to read pre-CTF resident frame");
					}
					saved_frames.push_back(std::move(cp));
				}
			}

			const std::vector<relion_tomo::TomoReconCtfParams> h_ctfs = packCtfParams(tomogram.centralCTFs, fc);
			std::string ctf_fail;
			const bool res_ctf_ok = gpu_session.runApplyCtfResident(
				need_psf_stack_gpu, pixelSizeAct, h_ctfs.data(), &ctf_fail);

			if (res_ctf_ok)
			{
				ctf_already_done = true;
				if (do_selfcheck_gpu)
				{
					const double box_size_x = pixelSizeAct * w_stackAct;
					const double box_size_y = pixelSizeAct * h_stackAct;
					for (size_t ci = 0; ci < check_frames.size(); ci++)
					{
						const int f = check_frames[ci];
						BufferedImage<float> frame = saved_frames[ci];
						BufferedImage<fComplex> frameFS;
						FFT::FourierTransform(frame, frameFS, FFT::Both);

						CTF ctf = tomogram.centralCTFs[f];
						BufferedImage<fComplex> ctf2ImageFS(wh_stackAct, h_stackAct);
						for (int y = 0; y < h_stackAct; y++)
						for (int x = 0; x < wh_stackAct; x++)
						{
							const double xA = x / box_size_x;
							const double yA = (y < h_stackAct / 2 ? y : y - h_stackAct) / box_size_y;
							const float c = ctf.getCTF(xA, yA, false, false, true, false, 0.0, false);
							ctf2ImageFS(x, y) = fComplex(c * c, 0);
							frameFS(x, y) *= c;
						}

						BufferedImage<float> cpu_frame(w_stackAct, h_stackAct);
						FFT::inverseFourierTransform(frameFS, cpu_frame, FFT::Both);

						BufferedImage<float> gpu_frame_full(w_stackAct, h_stackAct);
						if (!gpu_session.copyStackFrameToHost(f, gpu_frame_full.data))
							REPORT_ERROR("relion_tomo_reconstruct_tomogram GPU self-check: failed to read post-CTF frame");
						BufferedImage<float> gpu_frame(cpu_frame.xdim, cpu_frame.ydim);
						for (int yy = 0; yy < cpu_frame.ydim; yy++)
						for (int xx = 0; xx < cpu_frame.xdim; xx++)
							gpu_frame(xx, yy) = gpu_frame_full(xx, yy);
						selfCheckFloatVolumeGpuVsCpu("applyCtf/stackAct", gpu_frame, cpu_frame, 1e-4);

						if (gpu_session.hasResidentPsfStack())
						{
							BufferedImage<float> cpu_psf(w_stackAct, h_stackAct);
							FFT::inverseFourierTransform(ctf2ImageFS, cpu_psf, FFT::Both);

							BufferedImage<float> gpu_psf_full(w_stackAct, h_stackAct);
							if (!gpu_session.copyPsfFrameToHost(f, gpu_psf_full.data))
								REPORT_ERROR("relion_tomo_reconstruct_tomogram GPU self-check: failed to read post-CTF PSF frame");
							BufferedImage<float> gpu_psf_frame(cpu_psf.xdim, cpu_psf.ydim);
							for (int yy = 0; yy < cpu_psf.ydim; yy++)
							for (int xx = 0; xx < cpu_psf.xdim; xx++)
								gpu_psf_frame(xx, yy) = gpu_psf_full(xx, yy);
							selfCheckFloatVolumeGpuVsCpu("applyCtf/psfStack", gpu_psf_frame, cpu_psf, 1e-4);
						}
					}
				}
			}
			else
			{
				// VRAM too tight for resident applyCtf: stage untouched d_stackAct_ to host and fall back cleanly
				stackAct.resize(w_stackAct, h_stackAct, fc);
				if (!gpu_session.copyStackToHost(stackAct.data))
				{
					REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU resident applyCtf fallback failed: " << ctf_fail);
				}
				gpu_session.release();
			}
		}

		if (gpu_session.hasResidentStack())
		{
			if (!do_multiple) Log::print("Backprojecting");

			if (do_selfcheck_gpu)
			{
				stackAct.resize(w_stackAct, h_stackAct, fc);
				if (!gpu_session.copyStackToHost(stackAct.data))
					REPORT_ERROR("relion_tomo_reconstruct_tomogram GPU self-check: failed to copy resident stackAct");
				if (applyCtf && do_wiener_stage && gpu_session.hasResidentPsfStack())
				{
					psfStack.resize(w_stackAct, h_stackAct, fc);
					if (!gpu_session.copyPsfStackToHost(psfStack.data))
						REPORT_ERROR("relion_tomo_reconstruct_tomogram GPU self-check: failed to copy resident psfStack");
				}
			}

			const std::vector<relion_tomo::TomoReconProj2x4> h_proj_res = packProj2x4(projAct);
			std::vector<float> psf_fallback_vec;
			std::vector<float> out_pre_wiener_dbg;
			std::vector<float> psf_dbg;
			std::string bp_fail;

			const bool bp_res_ok = gpu_session.runBackprojectAndOptionalWienerResident(
				h_proj_res.data(),
				out.data,
				do_wiener_stage ? &psf_fallback_vec : nullptr,
				w1,
				h1,
				t1,
				orig.x,
				orig.y,
				orig.z,
				spacing_act,
				taperFalloff,
				taperDist,
				do_wiener_stage,
				applyCtf,
				do_wiener_stage ? (1.0 / SNR) : 0.0,
				&resident_wiener_done,
				(do_selfcheck_gpu && do_wiener_stage) ? &out_pre_wiener_dbg : nullptr,
				(do_selfcheck_gpu && do_wiener_stage) ? &psf_dbg : nullptr,
				&bp_fail);

			if (bp_res_ok)
			{
				resident_pipeline_done = true;

				if (do_wiener_stage && resident_wiener_done)
				{
					const int w1_out = 2 * (w1 / 2);
					if (w1_out != w1)
					{
						BufferedImage<float> out_even(w1_out, h1, t1);
						std::memcpy(
							out_even.data,
							out.data,
							static_cast<size_t>(w1_out) * static_cast<size_t>(h1) * static_cast<size_t>(t1) * sizeof(float));
						out = out_even;
					}

					if (do_selfcheck_gpu)
					{
						BufferedImage<float> pre_vol(w1, h1, t1);
						pre_vol.dataVec.swap(out_pre_wiener_dbg);
						pre_vol.data = pre_vol.dataVec.data();
						selfCheckBackprojectGpuVsCpu(
							"backproject", stackAct, projAct, pre_vol, orig,
							spacing_act, taperFalloff, taperDist, n_threads);

						BufferedImage<float> psf_vol(w1, h1, t1);
						psf_vol.dataVec.swap(psf_dbg);
						psf_vol.data = psf_vol.dataVec.data();
						if (applyCtf)
						{
							selfCheckBackprojectGpuVsCpu(
								"backproject/psf", psfStack, projAct, psf_vol, orig,
								spacing_act, taperFalloff, taperDist, n_threads);
						}
						else
						{
							selfCheckBackprojectPsfGpuVsCpu(projAct, psf_vol, spacing_act, n_threads);
						}

						Reconstruction::correct3D_RS(pre_vol, psf_vol, pre_vol, 1.0 / SNR, n_threads);
						selfCheckFloatVolumeGpuVsCpu("correct3D_RS", out, pre_vol, 1e-4);
					}
				}
				else if (do_wiener_stage && !resident_wiener_done)
				{
					// Z-slab backproject from resident stacks completed; transfer PSF without copy
					psf_from_resident.xdim = w1;
					psf_from_resident.ydim = h1;
					psf_from_resident.zdim = t1;
					psf_from_resident.dataVec.swap(psf_fallback_vec);
					psf_from_resident.data = psf_from_resident.dataVec.data();

					if (do_selfcheck_gpu)
					{
						selfCheckBackprojectGpuVsCpu(
							"backproject", stackAct, projAct, out, orig,
							spacing_act, taperFalloff, taperDist, n_threads);
						if (applyCtf)
						{
							selfCheckBackprojectGpuVsCpu(
								"backproject/psf", psfStack, projAct, psf_from_resident, orig,
								spacing_act, taperFalloff, taperDist, n_threads);
						}
						else
						{
							selfCheckBackprojectPsfGpuVsCpu(projAct, psf_from_resident, spacing_act, n_threads);
						}
					}
				}
				else if (!do_wiener_stage && do_selfcheck_gpu)
				{
					selfCheckBackprojectGpuVsCpu(
						"backproject", stackAct, projAct, out, orig,
						spacing_act, taperFalloff, taperDist, n_threads);
				}

				gpu_session.release();
			}
			else
			{
				if (!gpu_session.hasResidentStack())
				{
					REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU resident backproject failed: " << bp_fail);
				}
				if (stackAct.getSize() == 0)
				{
					stackAct.resize(w_stackAct, h_stackAct, fc);
					if (!gpu_session.copyStackToHost(stackAct.data))
					{
						REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU fallback D2H(stackAct) failed: " << bp_fail);
					}
				}
				if (applyCtf && do_wiener_stage && gpu_session.hasResidentPsfStack() && psfStack.getSize() == 0)
				{
					psfStack.resize(w_stackAct, h_stackAct, fc);
					if (!gpu_session.copyPsfStackToHost(psfStack.data))
					{
						REPORT_ERROR_STR("relion_tomo_reconstruct_tomogram GPU fallback D2H(psfStack) failed: " << bp_fail);
					}
				}
				gpu_session.release();
			}
		}
	}
#endif

	if (!resident_pipeline_done)
	{
		out.fill(0.f);

		if (applyCtf && !ctf_already_done)
		{
			// modulate stackAct with CTF (mind the spacing)
			
			psfStack.resize(w_stackAct, h_stackAct, fc);

			bool ctf_done_on_gpu = false;
#ifdef _CUDA_ENABLED
			if (gpu_active)
			{
				std::vector<int> check_frames;
				std::vector<BufferedImage<float>> saved_frames;
				if (do_selfcheck_gpu && fc > 0)
				{
					const int n_chk = std::min(fc, 4);
					for (int i = 0; i < n_chk; i++)
					{
						const int fi = (n_chk == 1) ? 0 : static_cast<int>((static_cast<long long>(i) * (fc - 1)) / (n_chk - 1));
						if (check_frames.empty() || check_frames.back() != fi)
						{
							check_frames.push_back(fi);
							BufferedImage<float> cp(w_stackAct, h_stackAct);
							cp.copyFrom(stackAct.getSliceRef(fi));
							saved_frames.push_back(std::move(cp));
						}
					}
				}

				const std::vector<relion_tomo::TomoReconCtfParams> h_ctfs = packCtfParams(tomogram.centralCTFs, fc);
				std::string fail_reason;
				ctf_done_on_gpu = relion_tomo::tomoGpuApplyCtf(
					stackAct.data,
					psfStack.data,
					w_stackAct,
					h_stackAct,
					fc,
					pixelSizeAct,
					h_ctfs.data(),
					gpu_dev_id,
					min_free_gpu_bytes,
					&fail_reason);

				if (!ctf_done_on_gpu && (!do_multiple || mpi_rank == 0))
				{
					std::cerr << " + WARNING: GPU applyCtf fallback to CPU (" << fail_reason << ")" << std::endl;
				}

				if (ctf_done_on_gpu && do_selfcheck_gpu)
				{
					const double box_size_x = pixelSizeAct * w_stackAct;
					const double box_size_y = pixelSizeAct * h_stackAct;
					for (size_t ci = 0; ci < check_frames.size(); ci++)
					{
						const int f = check_frames[ci];
						BufferedImage<float> frame = saved_frames[ci];
						BufferedImage<fComplex> frameFS;
						FFT::FourierTransform(frame, frameFS, FFT::Both);

						CTF ctf = tomogram.centralCTFs[f];
						BufferedImage<fComplex> ctf2ImageFS(wh_stackAct, h_stackAct);
						for (int y = 0; y < h_stackAct; y++)
						for (int x = 0; x < wh_stackAct; x++)
						{
							const double xA = x / box_size_x;
							const double yA = (y < h_stackAct / 2 ? y : y - h_stackAct) / box_size_y;
							const float c = ctf.getCTF(xA, yA, false, false, true, false, 0.0, false);
							ctf2ImageFS(x, y) = fComplex(c * c, 0);
							frameFS(x, y) *= c;
						}

						BufferedImage<float> cpu_frame(w_stackAct, h_stackAct);
						FFT::inverseFourierTransform(frameFS, cpu_frame, FFT::Both);

						BufferedImage<float> gpu_frame(cpu_frame.xdim, cpu_frame.ydim);
						for (int yy = 0; yy < cpu_frame.ydim; yy++)
						for (int xx = 0; xx < cpu_frame.xdim; xx++)
							gpu_frame(xx, yy) = stackAct(xx, yy, f);
						selfCheckFloatVolumeGpuVsCpu("applyCtf/stackAct", gpu_frame, cpu_frame, 1e-4);

						BufferedImage<float> cpu_psf(w_stackAct, h_stackAct);
						FFT::inverseFourierTransform(ctf2ImageFS, cpu_psf, FFT::Both);

						BufferedImage<float> gpu_psf_frame(cpu_psf.xdim, cpu_psf.ydim);
						for (int yy = 0; yy < cpu_psf.ydim; yy++)
						for (int xx = 0; xx < cpu_psf.xdim; xx++)
							gpu_psf_frame(xx, yy) = psfStack(xx, yy, f);
						selfCheckFloatVolumeGpuVsCpu("applyCtf/psfStack", gpu_psf_frame, cpu_psf, 1e-4);
					}
				}
			}
#endif
			if (!ctf_done_on_gpu)
			{
				#pragma omp parallel for num_threads(n_threads)
				for (int f = 0; f < fc; f++)
				{
					BufferedImage<float> frame = stackAct.getSliceRef(f);
					
					BufferedImage<fComplex> frameFS;
					FFT::FourierTransform(frame, frameFS, FFT::Both);
					
					CTF ctf = tomogram.centralCTFs[f];
					
					
					BufferedImage<fComplex> ctf2ImageFS(wh_stackAct, h_stackAct);
					
					const double box_size_x = pixelSizeAct * w_stackAct;
					const double box_size_y = pixelSizeAct * h_stackAct;
					
					for (int y = 0; y < h_stackAct;  y++)
					for (int x = 0; x < wh_stackAct; x++)
					{
						const double xA = x / box_size_x;
						const double yA = (y < h_stackAct/2? y : y - h_stackAct) / box_size_y;
						
		                const float c = ctf.getCTF(xA, yA, false, false,
		                                           true, false, 0.0, false);

						
						ctf2ImageFS(x,y) = fComplex(c*c,0);
						frameFS(x,y) *= c;
					}
					
					FFT::inverseFourierTransform(frameFS, frame, FFT::Both);
					if (frame.xdim == w_stackAct && frame.ydim == h_stackAct)
					{
						stackAct.getSliceRef(f).copyFrom(frame);
					}
					else
					{
						for (int yy = 0; yy < h_stackAct; yy++)
						{
							for (int xx = 0; xx < frame.xdim; xx++)
								stackAct(xx, yy, f) = frame(xx, yy);
							for (int xx = frame.xdim; xx < w_stackAct; xx++)
								stackAct(xx, yy, f) = 0.0f;
						}
					}
					
					FFT::inverseFourierTransform(ctf2ImageFS, frame, FFT::Both);
					if (frame.xdim == w_stackAct && frame.ydim == h_stackAct)
					{
						psfStack.getSliceRef(f).copyFrom(frame);
					}
					else
					{
						for (int yy = 0; yy < h_stackAct; yy++)
						{
							for (int xx = 0; xx < frame.xdim; xx++)
								psfStack(xx, yy, f) = frame(xx, yy);
							for (int xx = frame.xdim; xx < w_stackAct; xx++)
								psfStack(xx, yy, f) = 0.0f;
						}
					}
				}
				relion_tomo::checkPendingSelfCheckError();
			}
		}	
		
		if (applyPreWeight)
		{
	        stackAct = RealSpaceBackprojection::preWeight(stackAct, projAct, n_threads);
		}

	    if (!do_multiple) Log::print("Backprojecting");
		
		bool bp_done_on_gpu = false;
#ifdef _CUDA_ENABLED
		std::vector<relion_tomo::TomoReconProj2x4> h_proj_gpu;
		if (gpu_active)
		{
			h_proj_gpu = packProj2x4(projAct);
			std::string fail_reason;
			bp_done_on_gpu = relion_tomo::tomoGpuBackproject(
				stackAct.data,
				stackAct.xdim,
				stackAct.ydim,
				fc,
				h_proj_gpu.data(),
				out.data,
				w1,
				h1,
				t1,
				orig.x,
				orig.y,
				orig.z,
				spacing_act,
				taperFalloff,
				taperDist,
				false,
				gpu_dev_id,
				min_free_gpu_bytes,
				&fail_reason);

			if (!bp_done_on_gpu && (!do_multiple || mpi_rank == 0))
			{
				std::cerr << " + WARNING: GPU backproject fallback to CPU (" << fail_reason << ")" << std::endl;
			}
			if (bp_done_on_gpu && do_selfcheck_gpu)
			{
				selfCheckBackprojectGpuVsCpu(
					"backproject", stackAct, projAct, out, orig,
					spacing_act, taperFalloff, taperDist, n_threads);
			}
		}
#endif
		if (!bp_done_on_gpu)
		{
			out.fill(0.f);
			RealSpaceBackprojection::backproject(
				stackAct, projAct, out, n_threads,
				orig, spacing_act, RealSpaceBackprojection::Linear, taperFalloff, taperDist);
		}
		
		
		if (do_wiener_stage)
		{
			BufferedImage<float> psf(w1, h1, t1);
			psf.fill(0.f);
			
			if (applyCtf)
			{
				bool psf_bp_done_on_gpu = false;
#ifdef _CUDA_ENABLED
				if (gpu_active)
				{
					std::string fail_reason;
					psf_bp_done_on_gpu = relion_tomo::tomoGpuBackproject(
						psfStack.data,
						psfStack.xdim,
						psfStack.ydim,
						fc,
						h_proj_gpu.data(),
						psf.data,
						w1,
						h1,
						t1,
						orig.x,
						orig.y,
						orig.z,
						spacing_act,
						taperFalloff,
						taperDist,
						false,
						gpu_dev_id,
						min_free_gpu_bytes,
						&fail_reason);

					if (!psf_bp_done_on_gpu && (!do_multiple || mpi_rank == 0))
					{
						std::cerr << " + WARNING: GPU PSF backproject fallback to CPU (" << fail_reason << ")" << std::endl;
					}
					if (psf_bp_done_on_gpu && do_selfcheck_gpu)
					{
						selfCheckBackprojectGpuVsCpu(
							"backproject/psf", psfStack, projAct, psf, orig,
							spacing_act, taperFalloff, taperDist, n_threads);
					}
				}
#endif
				if (!psf_bp_done_on_gpu)
				{
					psf.fill(0.f);
					RealSpaceBackprojection::backproject(
							psfStack, projAct, psf, n_threads, 
							orig, spacing_act, RealSpaceBackprojection::Linear, taperFalloff, taperDist);
				}
			}
			else
			{
				bool psf_done_on_gpu = false;
#ifdef _CUDA_ENABLED
				if (gpu_active)
				{
					std::string fail_reason;
					psf_done_on_gpu = relion_tomo::tomoGpuBackprojectPsf(
						h_proj_gpu.data(),
						fc,
						psf.data,
						w1,
						h1,
						t1,
						spacing_act,
						false,
						gpu_dev_id,
						min_free_gpu_bytes,
						&fail_reason);

					if (!psf_done_on_gpu && (!do_multiple || mpi_rank == 0))
					{
						std::cerr << " + WARNING: GPU backprojectPsf fallback to CPU (" << fail_reason << ")" << std::endl;
					}
					if (psf_done_on_gpu && do_selfcheck_gpu)
					{
						selfCheckBackprojectPsfGpuVsCpu(projAct, psf, spacing_act, n_threads);
					}
				}
#endif
				if (!psf_done_on_gpu)
				{
					psf.fill(0.f);
					RealSpaceBackprojection::backprojectPsf(
							stackAct, projAct, psf, n_threads, orig, spacing_act);
				}
			}

			bool wiener_done_on_gpu = false;
#ifdef _CUDA_ENABLED
			if (gpu_active)
			{
				BufferedImage<float> out_cpu_ref;
				if (do_selfcheck_gpu)
				{
					out_cpu_ref = out;
				}

				const int w1_out = 2 * (w1 / 2);
				BufferedImage<float> out_even;
				float* dst_ptr = out.data;
				if (w1_out != w1)
				{
					out_even.resize(w1_out, h1, t1);
					dst_ptr = out_even.data;
				}

				std::string fail_reason;
				wiener_done_on_gpu = relion_tomo::tomoGpuCorrect3D_RS(
					out.data,
					psf.data,
					dst_ptr,
					w1,
					h1,
					t1,
					1.0 / SNR,
					gpu_dev_id,
					min_free_gpu_bytes,
					&fail_reason);

				if (wiener_done_on_gpu && w1_out != w1)
				{
					out = out_even;
				}

				if (!wiener_done_on_gpu && (!do_multiple || mpi_rank == 0))
				{
					std::cout << " + Note: GPU 3D Wiener filter falling back to multi-threaded CPU FFTW ("
					          << fail_reason << ")" << std::endl;
				}

				if (wiener_done_on_gpu && do_selfcheck_gpu)
				{
					Reconstruction::correct3D_RS(out_cpu_ref, psf, out_cpu_ref, 1.0 / SNR, n_threads);
					selfCheckFloatVolumeGpuVsCpu("correct3D_RS", out, out_cpu_ref, 1e-4);
				}
			}
#endif
			if (!wiener_done_on_gpu)
			{
				Reconstruction::correct3D_RS(out, psf, out, 1.0 / SNR, n_threads);
			}
		}
	}
	else if (do_wiener_stage && !resident_wiener_done)
	{
		// Resident Z-slab backproject succeeded, but 3D Wiener exceeded 65% VRAM budget while stacks were live;
		// now that all stacks are freed, try tomoGpuCorrect3D_RS (75% budget) and fall back to CPU FFTW if needed.
		bool wiener_done_on_gpu = false;
#ifdef _CUDA_ENABLED
		if (gpu_active)
		{
			BufferedImage<float> out_cpu_ref;
			if (do_selfcheck_gpu)
			{
				out_cpu_ref = out;
			}

			const int w1_out = 2 * (w1 / 2);
			BufferedImage<float> out_even;
			float* dst_ptr = out.data;
			if (w1_out != w1)
			{
				out_even.resize(w1_out, h1, t1);
				dst_ptr = out_even.data;
			}

			std::string fail_reason;
			wiener_done_on_gpu = relion_tomo::tomoGpuCorrect3D_RS(
				out.data,
				psf_from_resident.data,
				dst_ptr,
				w1,
				h1,
				t1,
				1.0 / SNR,
				gpu_dev_id,
				min_free_gpu_bytes,
				&fail_reason);

			if (wiener_done_on_gpu && w1_out != w1)
			{
				out = out_even;
			}

			if (!wiener_done_on_gpu && (!do_multiple || mpi_rank == 0))
			{
				std::cout << " + Note: GPU 3D Wiener filter falling back to multi-threaded CPU FFTW ("
				          << fail_reason << ")" << std::endl;
			}

			if (wiener_done_on_gpu && do_selfcheck_gpu)
			{
				Reconstruction::correct3D_RS(out_cpu_ref, psf_from_resident, out_cpu_ref, 1.0 / SNR, n_threads);
				selfCheckFloatVolumeGpuVsCpu("correct3D_RS", out, out_cpu_ref, 1e-4);
			}
		}
#endif
		if (!wiener_done_on_gpu)
		{
			Reconstruction::correct3D_RS(out, psf_from_resident, out, 1.0 / SNR, n_threads);
		}
	}

    if (!do_multiple) Log::print("Writing output");

    const double samplingRate = tomogramSet.getTiltSeriesPixelSize(tomoIndex) * spacing_act;
    const FileName fn_out = doEven
        ? getOutputFileName(tomoIndex, true, false)
        : (doOdd ? getOutputFileName(tomoIndex, false, true) : getOutputFileName(tomoIndex, false, false));

    // Also add the tomogram sizes and name to the tomogramSet (strictly on main thread)
    tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_X, w, tomoIndex);
    tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_Y, h, tomoIndex);
    tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_Z, d, tomoIndex);

    if (doEven)
    	tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF1_FILE_NAME, fn_out, tomoIndex);
    else if (doOdd)
        tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF2_FILE_NAME, fn_out, tomoIndex);
    else  
        tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME, fn_out, tomoIndex);

    BufferedImage<float> proj;
    FileName fn_proj;
    if (do_2dproj)
    {
        proj.resize(w1, h1);
        proj.fill(0.f);
        int minz = out.zdim/2 + centre_2dproj - thickness_2dproj/2;
        int maxz = out.zdim/2 + centre_2dproj + thickness_2dproj/2;
        for (int z = 0; z < out.zdim; z++)
        {
            if (z >= minz && z <= maxz)
            {
                for (int y = 0; y < out.ydim; y++)
                    for (int x = 0; x < out.xdim; x++)
                        proj(x, y) += out(x, y, z);
            }
        }
        fn_proj = doEven
            ? getOutputFileName(tomoIndex, true, false, true)
            : (doOdd ? getOutputFileName(tomoIndex, false, true, true) : getOutputFileName(tomoIndex, false, false, true));

        if (doEven)
            tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_PROJ2D_HALF1_FILE_NAME, fn_proj, tomoIndex);
        else if (doOdd)
            tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_PROJ2D_HALF2_FILE_NAME, fn_proj, tomoIndex);
        else
            tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_PROJ2D_FILE_NAME, fn_proj, tomoIndex);
    }

    if (asyncCtx != nullptr && asyncCtx->use_async_write)
    {
        OwnedFloatVolume owned_out = OwnedFloatVolume::stealFrom(out);
        OwnedFloatVolume owned_proj = do_2dproj ? OwnedFloatVolume::stealFrom(proj) : OwnedFloatVolume{};
        const bool write_proj = do_2dproj;
        asyncCtx->writer.submit(
            [v_out = std::move(owned_out), v_proj = std::move(owned_proj),
             fn_out, fn_proj, write_proj, samplingRate]()
            {
                v_out.write(fn_out, samplingRate);
                if (write_proj)
                {
                    v_proj.write(fn_proj, samplingRate);
                }
            });
    }
    else
    {
        out.write(fn_out, samplingRate);
        if (do_2dproj)
        {
            proj.write(fn_proj, samplingRate);
        }
    }

}

void TomoBackprojectProgram::setMetaDataAllTomograms()
{

    for (int tomoIndex = 0; tomoIndex < tomogramSet.size(); tomoIndex++)
    {

        // SHWS 19apr2023: need to do this again for all tomograms: after completion of MPI job, leader does not know about the tomograms of the followers.
        Tomogram tomogram;
        tomogram = tomogramSet.loadTomogram(tomoIndex, false);
        if (!tomogram.hasMatrices) REPORT_ERROR("ERROR: tomograms do not have tilt series alignment parameters to calculate projectionMatrices");

        if (!fourierInversion)
        {
            // Ensure rlnCtfScalefactor is initialised consistently on rank 0 for tomograms processed by follower ranks
            initialiseCtfScaleFactors(tomoIndex, tomogram);
        }

        double pixelSizeAct = tomogramSet.getTiltSeriesPixelSize(tomoIndex);
        double spacing_act = spacing;
        if (angpix_spacing > 0.)
        {
            if (fourierInversion && tomogram.imageSize.x > 0 && tomogram.imageSize.y > 0)
            {
                int square_box = (tomogram.imageSize.x == tomogram.imageSize.y)
                        ? tomogram.imageSize.x
                        : XMIPP_MAX(tomogram.imageSize.x, tomogram.imageSize.y);
                square_box += static_cast<int>(0.2 * square_box);
                if (square_box % 2 != 0) square_box++;
                int new_box = ROUND(square_box * (pixelSizeAct / angpix_spacing));
                new_box -= new_box % 2;
                if (new_box > 0)
                {
                    const double real_angpix_spacing = square_box * pixelSizeAct / new_box;
                    spacing_act = real_angpix_spacing / pixelSizeAct;
                }
                else
                {
                    spacing_act = angpix_spacing / pixelSizeAct;
                }
            }
            else
            {
                spacing_act = angpix_spacing / pixelSizeAct;
            }
        }
        if (fourierInversion || std::abs(spacing_act - 1.0) > 1e-2)
            tomogramSet.globalTable.setValue(EMDL_TOMO_TOMOGRAM_BINNING, spacing_act, tomoIndex);

        // Also add the tomogram sizes and name to the tomogramSet
        tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_X, w, tomoIndex);
        tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_Y, h, tomoIndex);
        tomogramSet.globalTable.setValue(EMDL_TOMO_SIZE_Z, d, tomoIndex);

        // And the Bfactor per e/A^2 dose, if provided
        if (BfactorPerElectronDose > 0.)
            tomogramSet.globalTable.setValue(EMDL_CTF_BFACTOR_PERELECTRONDOSE, BfactorPerElectronDose, tomoIndex);

        if (do_even_odd_tomograms)
        {
            tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF1_FILE_NAME,
                                             getOutputFileName(tomoIndex, true, false), tomoIndex);
            tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF2_FILE_NAME,
                                             getOutputFileName(tomoIndex, false, true), tomoIndex);
        }
        else
        {
            tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME,
                                             getOutputFileName(tomoIndex, false, false), tomoIndex);
        }

        if (do_2dproj)
        {
            if (do_even_odd_tomograms)
            {
                tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_PROJ2D_HALF1_FILE_NAME, getOutputFileName(tomoIndex, true, false, true), tomoIndex);
                tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_PROJ2D_HALF2_FILE_NAME, getOutputFileName(tomoIndex, false, true, true), tomoIndex);
            }
            else
            {
                tomogramSet.globalTable.setValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_PROJ2D_FILE_NAME, getOutputFileName(tomoIndex, false, false, true), tomoIndex);
            }
        }
    }

}

FileName TomoBackprojectProgram::getOutputFileName(int index, bool nameEven, bool nameOdd, bool is_2dproj)
{
    // If we're reconstructing many tomograms, or the output filename is a directory: use standardized output filenames
    FileName fn_result = outFn;

    std::string dirname = (is_2dproj) ? "projections/" : "tomograms/";
    if (do_even_odd_tomograms)
    {
		if (nameEven)
		{
			fn_result += dirname + "rec_" + tomogramSet.getTomogramName(index)+"_half1.mrc";
		}
		else if (nameOdd)
		{
			fn_result += dirname + "rec_" + tomogramSet.getTomogramName(index)+"_half2.mrc";
		}
    }
	else
	{
	    fn_result += dirname + "rec_" + tomogramSet.getTomogramName(index)+".mrc";
	}

    if (!exists(fn_result.beforeLastOf("/"))) mktree(fn_result.beforeLastOf("/"));

    return fn_result;

}
