#ifndef BACKPROJECT_PROGRAM_H
#define BACKPROJECT_PROGRAM_H

#include <exception>
#include <string>
#include <thread>
#include <vector>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/tomography/optimisation_set.h>

class TomogramSet;
class ParticleSet;
class AberrationsCache;
class ParticleIndex;

#ifdef _CUDA_ENABLED
namespace relion_tomo
{
class TomoReconPartGpuContext;
class TomoReconPartFinaliseGpuSession;
}
#endif


class ReconstructParticleProgram
{
	public:
		
		ReconstructParticleProgram();
		virtual ~ReconstructParticleProgram();
		

			OptimisationSet optimisationSet;
			std::string outDir, symmName, tmpOutRoot;

			
			bool
				do_whiten, no_reconstruction, only_do_unfinished,
				run_from_GUI, run_from_MPI,
				no_backup, do_circle_crop, do_ctf,
				do_gpu;

			std::string gpu_ids;
			int gpu_device_id;

			int boxSize, cropSize, num_threads, outer_threads, inner_threads, max_mem_GB;

			double SNR, taper, binning, freqCutoffFract;

			int nr_helical_asu;
			double helical_rise, helical_twist;


		void readBasicParameters(int argc, char *argv[]);
		virtual void readParameters(int argc, char *argv[]);
		virtual void run();


	protected:

		bool initGpuDevice(
				int mpi_rank,
				int mpi_size,
				const char* prog_name,
				bool verbose);

		void joinPendingBackup(bool rethrow = true);

		void processTomograms(
				const std::vector<int>& tomoIndices,
				const TomogramSet& tomoSet,
				const ParticleSet& dataSet,
				const std::vector<std::vector<ParticleIndex>>& particles,
				const AberrationsCache& aberrationsCache,
				std::vector<BufferedImage<dComplex>>& dataImgFS,
				std::vector<BufferedImage<double>>& ctfImgFS,
				const double binnedOutPixelSize,
				int s02D,
				bool do_ctf,
				bool flip_value,
				int verbosity,
				bool per_tomogram_progress
#ifdef _CUDA_ENABLED
				, relion_tomo::TomoReconPartGpuContext* externalGpuCtx = nullptr,
				bool* externalDidSelfCheck = nullptr,
				bool* externalGpuAccumDirty = nullptr
#endif
				);

		void finalise(
				std::vector<BufferedImage<dComplex>>& dataImgFS,
				std::vector<BufferedImage<double>>& ctfImgFS,
                const ParticleSet& dataSet,
                const double binnedOutPixelSize);

		void symmetrise(
				std::vector<BufferedImage<dComplex>>& dataImgFS,
				std::vector<BufferedImage<double>>& ctfImgFS,
				double binnedOutPixelSize);

		void reconstruct(
				BufferedImage<double>& dataImgRS,
				BufferedImage<double>& dataImgDivRS,
				BufferedImage<double>& ctfImgFS,
				BufferedImage<dComplex>& dataImgFS
#ifdef _CUDA_ENABLED
				, relion_tomo::TomoReconPartFinaliseGpuSession* gpuSession = nullptr
#endif
				);

		void writeOutput(
				const BufferedImage<double>& corrected,
				const BufferedImage<double>& data,
				const BufferedImage<double>& weight,
				const std::string& tag,
				double pixelSize);

	private:

		std::thread backup_thread_;
		std::exception_ptr backup_exception_;
		std::vector<BufferedImage<dComplex>> backup_data_buf_;
		std::vector<BufferedImage<double>> backup_ctf_buf_;
};

#endif
