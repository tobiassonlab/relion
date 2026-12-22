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

#include <unistd.h>
#include <string.h>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <src/image.h>
#include <src/backprojector.h>
#include <src/fftw.h>
#include <src/funcs.h>
#include <src/memory.h>
#include <src/euler.h>
#include <src/time.h>
#include <src/jaz/single_particle/complex_io.h>
#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#include <src/acc/cuda/cuda_reconstruct.h>
#endif



class ext_recons_parameters
{
	public:
   	FileName fn_star, fn_recons, fn_data_real, fn_data_imag, fn_weight, fn_out;
   	MultidimArray<RFLOAT> tau2;
   	RFLOAT tau2_fudge;
   	float padding_factor;
   	int ori_size, current_size, ref_dim;
   	int verb;
   	int nr_threads;
   	bool skip_gridding, do_map, do_gpu;
   	std::string gpu_ids;
   	size_t min_free_gpu_bytes;

	void usage()
	{
		std::cout
			<< "Usage: relion_external_reconstruct input.star [options]\n"
			<< "  --o <file.mrc>           Output reconstruction filename (overrides STAR result path)\n"
			<< "  --skip_gridding          Skip iterative gridding preweighting\n"
			<< "  --no_map                 Disable MAP tau2 regularisation\n"
			<< "  --j <int>                Number of CPU/FFTW threads (default: OMP_NUM_THREADS or 1)\n"
			<< "  --gpu [id]               Opt-in GPU acceleration (default: CPU-only; optional CUDA device ID)\n"
			<< "  --free_gpu_memory <MB>   Minimum free GPU memory in MB to leave untouched (default: 0)\n";
	}

	void initThreading()
	{
		nr_threads = std::max(1, nr_threads);
		relionInitCpuThreading(nr_threads);
	}

	void read(int argc, char **argv)
	{
		if (argc < 2)
		{
			REPORT_ERROR("  Usage: relion_external_reconstruct input.star [--o out.mrc] [--j threads] [--gpu [id]] [--skip_gridding] [--no_map]");
		}
		if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0)
		{
			usage();
			exit(RELION_EXIT_SUCCESS);
		}
		fn_star = argv[1];
		if (fn_star.getExtension() != "star")
		{
			// Allow flags before the positional input.star as a convenience while preserving stock behavior
			FileName found_star = "";
			for (int i = 1; i < argc; i++)
			{
				if (strcmp(argv[i], "--o") == 0 || strcmp(argv[i], "--j") == 0 ||
				    strcmp(argv[i], "--free_gpu_memory") == 0)
				{
					i++;
					continue;
				}
				if (strcmp(argv[i], "--gpu") == 0)
				{
					if (i + 1 < argc && argv[i + 1][0] != '-')
					{
						FileName cand = argv[i + 1];
						if (cand.getExtension() != "star")
							i++;
					}
					continue;
				}
				if (argv[i][0] == '-')
					continue;
				FileName cand = argv[i];
				if (cand.getExtension() == "star")
				{
					found_star = cand;
					break;
				}
			}
			if (found_star == "")
			{
				REPORT_ERROR(" ERROR: input argument does not have a .star extension.");
			}
			fn_star = found_star;
		}
		skip_gridding  = checkParameter(argc, argv, "--skip_gridding");
		do_map = !checkParameter(argc, argv, "--no_map");
		fn_out =  (checkParameter(argc, argv, "--o")) ? getParameter(argc, argv, "--o") : "";

		// CPU / FFTW thread count: --j overrides OMP_NUM_THREADS, defaulting to 1
		nr_threads = 1;
		const char *omp_env = std::getenv("OMP_NUM_THREADS");
		if (omp_env != NULL && omp_env[0] != '\0')
		{
			int env_threads = std::atoi(omp_env);
			if (env_threads > 0)
				nr_threads = env_threads;
		}
		if (checkParameter(argc, argv, "--j"))
		{
			nr_threads = textToInteger(getParameter(argc, argv, "--j", "1"));
		}
		nr_threads = std::max(1, nr_threads);

		// Strictly opt-in GPU acceleration: default is CPU-only (zero CUDA API calls)
		do_gpu = false;
		gpu_ids = "";
		if (checkParameter(argc, argv, "--gpu"))
		{
			std::string raw_gpu = getParameter(argc, argv, "--gpu", "default");
			if (raw_gpu == "none" || raw_gpu == "NONE" || raw_gpu == "off" || raw_gpu == "OFF" ||
			    raw_gpu == "cpu" || raw_gpu == "CPU")
			{
				do_gpu = false;
				gpu_ids = "";
			}
			else
			{
				do_gpu = true;
				FileName raw_fn = raw_gpu;
				if (raw_gpu.empty() || raw_gpu.rfind("--", 0) == 0 || raw_fn.getExtension() == "star")
					gpu_ids = "default";
				else
					gpu_ids = raw_gpu;
			}
		}

		min_free_gpu_bytes = 0;
		if (checkParameter(argc, argv, "--free_gpu_memory"))
		{
			double mb = textToFloat(getParameter(argc, argv, "--free_gpu_memory", "0"));
			if (mb > 0.0)
				min_free_gpu_bytes = static_cast<size_t>(mb * 1024.0 * 1024.0);
		}

		initThreading();

		MetaDataTable MDlist, MDtau;
		MDlist.read(fn_star, "external_reconstruct_general");
		MDlist.getValue(EMDL_OPTIMISER_EXTERNAL_RECONS_DATA_REAL, fn_data_real);
		MDlist.getValue(EMDL_OPTIMISER_EXTERNAL_RECONS_DATA_IMAG, fn_data_imag);
		MDlist.getValue(EMDL_OPTIMISER_EXTERNAL_RECONS_WEIGHT, fn_weight);
		MDlist.getValue(EMDL_OPTIMISER_EXTERNAL_RECONS_RESULT, fn_recons);
		MDlist.getValue(EMDL_MLMODEL_TAU2_FUDGE_FACTOR, tau2_fudge);
		MDlist.getValue(EMDL_MLMODEL_PADDING_FACTOR, padding_factor);
		MDlist.getValue(EMDL_MLMODEL_DIMENSIONALITY, ref_dim);
		MDlist.getValue(EMDL_MLMODEL_ORIGINAL_SIZE, ori_size);
		MDlist.getValue(EMDL_MLMODEL_CURRENT_SIZE, current_size);

		if (fn_out != "") fn_recons = fn_out;

		MDtau.read(fn_star, "external_reconstruct_tau2");
		tau2.resize(MDtau.numberOfObjects());
		int idx = 0;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDtau)
		{
			RFLOAT mytau2;
			MDtau.getValue(EMDL_MLMODEL_TAU2_REF, mytau2);
			DIRECT_MULTIDIM_ELEM(tau2, idx) = mytau2;
			idx++;
		}

	}

	void reconstruct()
	{
		BackProjector BP(ori_size, ref_dim, "C1", TRILINEAR, padding_factor);
		BP.initZeros(current_size);

		if (skip_gridding) BP.skip_gridding = skip_gridding;

		Image<Complex> Idata;
		Image<RFLOAT> Iweight;
		std::string fn_ext = "."+fn_data_real.getExtension();
		std::string fn_root = fn_data_real.beforeFirstOf("_real");
		ComplexIO::read(Idata, fn_root, fn_ext);
		Iweight.read(fn_weight);

		// Could there be a 1-pixel different in size? use FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM to be safe
		const int r_max = current_size / 2;
		const int r_max2 = ROUND(r_max * padding_factor) * ROUND(r_max * padding_factor);
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Idata())
		{
			if (kp*kp + ip*ip + jp*jp < r_max2)
			{
				A3D_ELEM(BP.data, kp, ip, jp) = DIRECT_A3D_ELEM(Idata(), k, i, j);
				A3D_ELEM(BP.weight, kp, ip, jp) = DIRECT_A3D_ELEM(Iweight(), k, i, j);
			}
		}
		Idata.clear();

		bool use_gpu = false;
		int gpu_dev_id = 0;
#ifdef _CUDA_ENABLED
		// Strictly opt-in: execute ZERO CUDA API calls unless --gpu was explicitly passed
		if (do_gpu)
		{
			const char *no_gpu_env = std::getenv("RELION_NO_GPU_RECON");
			if (no_gpu_env != NULL && no_gpu_env[0] != '\0' && strcmp(no_gpu_env, "0") != 0 &&
			    strcmp(no_gpu_env, "false") != 0 && strcmp(no_gpu_env, "FALSE") != 0)
			{
				use_gpu = false;
			}
			else
			{
				std::vector<int> devs;
				if (cudaResolveGpuDevices(gpu_ids, devs) && !devs.empty())
				{
					gpu_dev_id = devs[0];
					if (cudaSetDevice(gpu_dev_id) == cudaSuccess)
					{
						use_gpu = true;
					}
					else
					{
						cudaGetLastError();
						std::cerr << "WARNING: cudaSetDevice(" << gpu_dev_id
						          << ") failed in relion_external_reconstruct; falling back to CPU." << std::endl;
					}
				}
				else
				{
					std::cerr << "WARNING: No valid CUDA device resolved for --gpu \"" << gpu_ids
					          << "\"; falling back to CPU." << std::endl;
				}
			}
		}
#else
		if (do_gpu)
		{
			std::cerr << "WARNING: RELION was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
		}
#endif

		BP.reconstruct(Iweight(), 10, do_map, tau2, tau2_fudge,
		               1., -1, false, 0, use_gpu, gpu_dev_id, min_free_gpu_bytes);
		Iweight.write(fn_recons);
	}

};


int main(int argc, char *argv[])
{
	ext_recons_parameters prm;

	try
	{
		prm.read(argc, argv);

		prm.reconstruct();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
