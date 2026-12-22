/***************************************************************************
 *
 * Author: "Jasenko Zivanov"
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

#include "defocus_estimator.h"
#include "defocus_helper.h"
#include "ctf_refiner.h"

#include <src/ctf.h>
#include <src/time.h>
#include <src/acc/settings.h>
#include <src/acc/cuda/cuda_ctf_refine.h>
#include <atomic>

#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/fftw_helper.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/single_particle/ctf/modular_ctf_optimisation.h>
#include <src/jaz/optimization/lbfgs.h>

#include <algorithm>
#include <cmath>
#include <limits>

using namespace gravis;

namespace
{

bool solveSPD3x3(
	double m00, double m01, double m02,
	double m11, double m12, double m22,
	double b0, double b1, double b2,
	double& x0, double& x1, double& x2)
{
	if (!(m00 > 0.0 && m11 > 0.0 && m22 > 0.0)) return false;
	if (!std::isfinite(m00) || !std::isfinite(m01) || !std::isfinite(m02) ||
	    !std::isfinite(m11) || !std::isfinite(m12) || !std::isfinite(m22) ||
	    !std::isfinite(b0)  || !std::isfinite(b1)  || !std::isfinite(b2))
	{
		return false;
	}

	// Symmetric Jacobi preconditioning D * M * D with unit diagonal
	const double d0 = 1.0 / std::sqrt(m00);
	const double d1 = 1.0 / std::sqrt(m11);
	const double d2 = 1.0 / std::sqrt(m22);

	const double a01 = m01 * d0 * d1;
	const double a02 = m02 * d0 * d2;
	const double a12 = m12 * d1 * d2;

	// Exact 3x3 Cholesky L * L^T = D * M * D
	const double l10 = a01;
	const double l20 = a02;
	const double s11 = 1.0 - l10 * l10;
	if (!(s11 > 1e-15)) return false;
	const double l11 = std::sqrt(s11);
	const double l21 = (a12 - l20 * l10) / l11;
	const double s22 = 1.0 - l20 * l20 - l21 * l21;
	if (!(s22 > 1e-15)) return false;
	const double l22 = std::sqrt(s22);

	// Forward substitution L * y = D * b
	const double y0 = b0 * d0;
	const double y1 = (b1 * d1 - l10 * y0) / l11;
	const double y2 = (b2 * d2 - l20 * y0 - l21 * y1) / l22;

	// Backward substitution L^T * z = y
	const double z2 = y2 / l22;
	const double z1 = (y1 - l21 * z2) / l11;
	const double z0 = y0 - l10 * z1 - l20 * z2;

	x0 = z0 * d0;
	x1 = z1 * d1;
	x2 = z2 * d2;
	return std::isfinite(x0) && std::isfinite(x1) && std::isfinite(x2);
}

double getCoordPixelSize(
	const MetaDataTable& mdt,
	const ObservationModel* obsModel,
	int p,
	int og)
{
	RFLOAT px = -1.0;
	if (mdt.containsLabel(EMDL_MICROGRAPH_PIXEL_SIZE))
	{
		if (mdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, px, p) && std::isfinite(px) && px > 0.0)
			return static_cast<double>(px);
	}
	if (obsModel != nullptr && og >= 0 && og < obsModel->opticsMdt.numberOfObjects() &&
	    obsModel->opticsMdt.containsLabel(EMDL_MICROGRAPH_PIXEL_SIZE))
	{
		if (obsModel->opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, px, og) && std::isfinite(px) && px > 0.0)
			return static_cast<double>(px);
	}
	if (obsModel != nullptr && og >= 0 && og < obsModel->numberOfOpticsGroups())
	{
		const double fallback = obsModel->getPixelSize(og);
		if (std::isfinite(fallback) && fallback > 0.0)
			return fallback;
	}
	return 1.0;
}

bool fitHuberPlane2D(
	const std::vector<double>& dX,
	const std::vector<double>& dY,
	const std::vector<double>& z1,
	const std::vector<double>& W,
	const std::vector<unsigned char>& valid,
	double delta,
	double lambda_s,
	double a0,
	double b0,
	double& a_out,
	double& b_out,
	double& c_out)
{
	const int pc = static_cast<int>(z1.size());
	double a = a0;
	double b = b0;
	double c = 0.0;

	constexpr int kMaxIrlsIters = 15;
	for (int iter = 0; iter < kMaxIrlsIters; iter++)
	{
		double m00 = lambda_s, m01 = 0.0, m02 = 0.0;
		double m11 = lambda_s, m12 = 0.0, m22 = 0.0;
		double rhs0 = lambda_s * a0, rhs1 = lambda_s * b0, rhs2 = 0.0;

		for (int p = 0; p < pc; p++)
		{
			if (!valid[p]) continue;

			double u = 1.0;
			if (iter > 0)
			{
				const double r = z1[p] - (a * dX[p] + b * dY[p] + c);
				const double ar = std::fabs(r);
				if (ar > delta)
				{
					u = delta / ar;
				}
			}

			const double w = W[p] * u;
			const double dx = dX[p];
			const double dy = dY[p];
			const double zp = z1[p];

			m00 += w * dx * dx;
			m01 += w * dx * dy;
			m02 += w * dx;
			m11 += w * dy * dy;
			m12 += w * dy;
			m22 += w;

			rhs0 += w * dx * zp;
			rhs1 += w * dy * zp;
			rhs2 += w * zp;
		}

		double a_new = 0.0, b_new = 0.0, c_new = 0.0;
		if (!solveSPD3x3(m00, m01, m02, m11, m12, m22, rhs0, rhs1, rhs2, a_new, b_new, c_new))
		{
			return false;
		}

		const bool converged = (iter > 0) &&
			(std::fabs(a_new - a) < 1e-10) &&
			(std::fabs(b_new - b) < 1e-10) &&
			(std::fabs(c_new - c) < 1e-7);

		a = a_new;
		b = b_new;
		c = c_new;

		if (converged) break;
	}

	a_out = a;
	b_out = b;
	c_out = c;
	return std::isfinite(a_out) && std::isfinite(b_out) && std::isfinite(c_out);
}

bool fitHuberIntercept1D(
	const std::vector<double>& dX,
	const std::vector<double>& dY,
	const std::vector<double>& z1,
	const std::vector<double>& W,
	const std::vector<unsigned char>& valid,
	double delta,
	double a_fixed,
	double b_fixed,
	double& c_out)
{
	const int pc = static_cast<int>(z1.size());
	double c = 0.0;

	constexpr int kMaxIrlsIters = 15;
	for (int iter = 0; iter < kMaxIrlsIters; iter++)
	{
		double w_sum = 0.0;
		double wz_sum = 0.0;

		for (int p = 0; p < pc; p++)
		{
			if (!valid[p]) continue;
			const double z_adj = z1[p] - (a_fixed * dX[p] + b_fixed * dY[p]);
			double u = 1.0;
			if (iter > 0)
			{
				const double ar = std::fabs(z_adj - c);
				if (ar > delta)
				{
					u = delta / ar;
				}
			}
			const double w = W[p] * u;
			w_sum += w;
			wz_sum += w * z_adj;
		}

		if (!(w_sum > 0.0) || !std::isfinite(w_sum) || !std::isfinite(wz_sum))
		{
			return false;
		}

		const double c_new = wz_sum / w_sum;
		if (!std::isfinite(c_new)) return false;

		const bool converged = (iter > 0) && (std::fabs(c_new - c) < 1e-7);
		c = c_new;
		if (converged) break;
	}

	c_out = c;
	return std::isfinite(c_out);
}

thread_local CudaCtfRefineContext* tls_active_gpu_ctx = nullptr;

struct ScopedTlsGpuCtx
{
	CudaCtfRefineContext* prev;
	explicit ScopedTlsGpuCtx(CudaCtfRefineContext* ctx) : prev(tls_active_gpu_ctx)
	{
		tls_active_gpu_ctx = ctx;
	}
	~ScopedTlsGpuCtx()
	{
		tls_active_gpu_ctx = prev;
	}
};

bool isDecoupledDefocusOnly(const ModularCtfOptimisation& mco)
{
	if (mco.getMode(ModularCtfOptimisation::Defocus) != ModularCtfOptimisation::PerParticle)
		return false;
	for (int cp = 0; cp < ModularCtfOptimisation::CtfParamCount; cp++)
	{
		if (cp == ModularCtfOptimisation::Defocus) continue;
		if (mco.getMode(static_cast<ModularCtfOptimisation::CtfParam>(cp)) != ModularCtfOptimisation::Fixed)
			return false;
	}
	return true;
}

bool trySolveDecoupledDefocus1DOnGpu(
	ModularCtfOptimisation& mco,
	const std::vector<double>& x_start,
	const double* prior_dz_plane,
	const double* prior_alpha,
	int max_iters,
	bool debug,
	const char* stage_label,
	std::vector<double>& x_out)
{
#ifndef _CUDA_ENABLED
	(void)mco; (void)x_start; (void)prior_dz_plane; (void)prior_alpha;
	(void)max_iters; (void)debug; (void)stage_label; (void)x_out;
	return false;
#else
	CudaCtfRefineContext* gpuCtx = tls_active_gpu_ctx;
	const int opt_mode = getCtfGpuOptMode();
	// Independent per-particle 1D Newton converges tighter than Stock's coupled micrograph L-BFGS
	// (shifting weakly constrained particles by up to ~25-45 A vs Stock's coupled stopping point).
	// Keep Stock coupled L-BFGS (accelerated by folded 56-reg k_evalDefocusOnlyFoldedFP64 + pinned I/O)
	// as the default for bit-exact Stock RELION 5.1.1 parity; enable 1D Newton only on explicit opt-in.
	const char* env_1d = std::getenv("RELION_CTF_GPU_1D_SOLVER");
	const bool enable_1d_newton = (env_1d != nullptr && env_1d[0] != '\0' && std::atoi(env_1d) > 0);
	if (!enable_1d_newton || gpuCtx == nullptr || opt_mode < 1 || debug || !isDecoupledDefocusOnly(mco))
		return false;

	const int pc = mco.getParticleCount();
	if (pc <= 0 || static_cast<int>(x_start.size()) != pc || max_iters <= 0)
		return false;

	std::vector<double> local_params;
	double* params_buf = nullptr;
	double* out_pin = nullptr;
	if (cudaCtfRefineGetLbfgsPinnedBuffers(gpuCtx, &params_buf, &out_pin))
	{
		// Write directly into pinned host staging buffer
	}
	else
	{
		local_params.resize(static_cast<size_t>(pc) * ModularCtfOptimisation::CtfParamCount);
		params_buf = local_params.data();
	}

	for (int p = 0; p < pc; p++)
	{
		double* dst = params_buf + static_cast<size_t>(p) * ModularCtfOptimisation::CtfParamCount;
		dst[ModularCtfOptimisation::Phase]               = mco.getParamValue(ModularCtfOptimisation::Phase, x_start, p);
		dst[ModularCtfOptimisation::Defocus]             = x_start[p];
		dst[ModularCtfOptimisation::Astigmatism1]        = mco.getParamValue(ModularCtfOptimisation::Astigmatism1, x_start, p);
		dst[ModularCtfOptimisation::Astigmatism2]        = mco.getParamValue(ModularCtfOptimisation::Astigmatism2, x_start, p);
		dst[ModularCtfOptimisation::SphericalAberration] = mco.getParamValue(ModularCtfOptimisation::SphericalAberration, x_start, p);
		dst[ModularCtfOptimisation::BFactor]             = mco.getParamValue(ModularCtfOptimisation::BFactor, x_start, p);
		dst[ModularCtfOptimisation::ScaleFactor]         = mco.getParamValue(ModularCtfOptimisation::ScaleFactor, x_start, p);
	}

	std::vector<double> dz_out(pc, 0.0);
	std::vector<int> conv_out(pc, 0);
	if (!cudaCtfRefineSolveDefocus1D(
			gpuCtx, pc, params_buf, prior_dz_plane, prior_alpha,
			max_iters, 1e-10, dz_out.data(), conv_out.data()))
	{
		return false;
	}

	bool all_conv = true;
	x_out.resize(pc);
	for (int p = 0; p < pc; p++)
	{
		if (conv_out[p] == 1 && std::isfinite(dz_out[p]))
		{
			x_out[p] = dz_out[p];
		}
		else
		{
			x_out[p] = x_start[p];
			all_conv = false;
		}
	}

	if (!all_conv)
	{
		if (prior_alpha != nullptr)
		{
			double stage3_eps = 1e-9;
			std::vector<double> g_tmp(pc, 0.0);
			mco.gradAndValue(x_out, g_tmp);
			double g2 = 0.0, x2 = 0.0;
			for (int p = 0; p < pc; p++)
			{
				g2 += g_tmp[p] * g_tmp[p];
				x2 += x_out[p] * x_out[p];
			}
			const double g0_norm = std::sqrt(g2);
			const double x0_norm = std::max(1.0, std::sqrt(x2));
			if (g0_norm > 0.0 && std::isfinite(g0_norm))
				stage3_eps = std::min(1e-9, std::max(1e-14, 1e-4 * (g0_norm / x0_norm)));
			x_out = LBFGS::optimize(x_out, mco, debug, max_iters, stage3_eps, 1e-12);
		}
		else
		{
			x_out = LBFGS::optimize(x_out, mco, debug, max_iters, 1e-9);
		}
	}

	// Live =2 self-check: cross-check GPU-resident 1D solver against Stock liblbfgs
	if (opt_mode == 2)
	{
		std::vector<double> x_ref;
		if (prior_alpha != nullptr)
		{
			double stage3_eps = 1e-9;
			std::vector<double> g_ref0(pc, 0.0);
			mco.gradAndValue(x_start, g_ref0);
			double g2 = 0.0, x2 = 0.0;
			for (int p = 0; p < pc; p++)
			{
				g2 += g_ref0[p] * g_ref0[p];
				x2 += x_start[p] * x_start[p];
			}
			const double g0_norm = std::sqrt(g2);
			const double x0_norm = std::max(1.0, std::sqrt(x2));
			if (g0_norm > 0.0 && std::isfinite(g0_norm))
				stage3_eps = std::min(1e-9, std::max(1e-14, 1e-4 * (g0_norm / x0_norm)));
			x_ref = LBFGS::optimize(x_start, mco, debug, max_iters, stage3_eps, 1e-12);
		}
		else
		{
			x_ref = LBFGS::optimize(x_start, mco, debug, max_iters, 1e-9);
		}

		const std::vector<double>& partK1 = mco.getPartK1();
		double max_dz_A = 0.0;
		for (int p = 0; p < pc; p++)
		{
			if (!std::isfinite(x_out[p]) || !std::isfinite(x_ref[p]))
			{
				REPORT_ERROR(std::string("RELION_CTF_GPU_OPT=2 1D GPU solver self-check FAILED (non-finite dz) in ") + stage_label);
			}
			const double k1p = (p < static_cast<int>(partK1.size()) && std::isfinite(partK1[p]) && partK1[p] > 0.0) ? partK1[p] : 1.0;
			const double dz_A = std::fabs(x_out[p] - x_ref[p]) / k1p;
			if (dz_A > max_dz_A) max_dz_A = dz_A;
		}

		std::vector<double> g_dummy(pc, 0.0);
		const double cost_gpu = mco.gradAndValue(x_out, g_dummy);
		const double cost_ref = mco.gradAndValue(x_ref, g_dummy);
		const double cost_abs = std::fabs(cost_gpu - cost_ref);
		const double cost_rel = cost_abs / std::max(1e-30, std::fabs(cost_ref));

		const bool dz_ok = std::isfinite(max_dz_A) && (max_dz_A <= 1e-2);
		const bool cost_ok = std::isfinite(cost_gpu) && std::isfinite(cost_ref)
		                  && (cost_abs <= 1e-15 + 1e-9 * std::fabs(cost_ref));
		if (!dz_ok || !cost_ok)
		{
			REPORT_ERROR(std::string("RELION_CTF_GPU_OPT=2 1D GPU solver self-check FAILED in ") + stage_label
				+ ": max_dz_A=" + std::to_string(max_dz_A)
				+ " cost_rel=" + std::to_string(cost_rel));
		}

		static std::atomic<int> solver1d_logs(0);
		if (solver1d_logs.fetch_add(1, std::memory_order_relaxed) < 4)
		{
			std::cout << " [RELION_CTF_GPU_OPT=2] PASS 1D GPU solver (" << stage_label
			          << ", pc=" << pc << ", all_conv=" << (all_conv ? 1 : 0)
			          << ", max_dz_A=" << max_dz_A << ", cost_rel=" << cost_rel << ")" << std::endl;
		}
	}

	return true;
#endif
}

} // anonymous namespace

DefocusEstimator::DefocusEstimator()
:	regDefocusSigma(-1.0), regDefocusPlane(false),
	regDefocusMinParticles(6), regDefocusUseTiltPrior(false),
	regSoftEffective(false), regPlaneEffective(false),
	write_temp_files(true), ready(false)
{}

void DefocusEstimator::read(IOParser &parser, int argc, char *argv[])
{
	fittingMode = parser.getOption("--fit_mode",          
                                     "String of 5 characters describing whether to fit the phase shift (1), \n\
                                      defocus (2), astigmatism (3), spherical aberration (4) and B-factors (5) \n\
                                      per particle ('p'), per micrograph ('m') or to keep them fixed ('f')\n\
                                      during the per-micrograph CTF refinement.", "fpmfm");
								   
	max_iters = textToInteger(parser.getOption("--max_defocus_iters", 
						"Maximum number of iterations for CTF refinement.", "100"));
			
	bruteForcePre = parser.checkOption("--bf0", 
                                     "Perform brute-force per-particle defocus search (as in RELION 3.0) prior \n\
                                      to the per-micrograph CTF refinement.");

    bruteForcePost = parser.checkOption("--bf1", 
						"Perform brute-force defocus search after CTF refinement.");
			
	bruteForceOnly = parser.checkOption("--bf_only", 
						"Skip CTF refinement and only perform a brute-force defocus search.");
									  
	defocusRange = textToDouble(parser.getOption("--bf_range", 
						"Defocus scan range (in A) for brute-force search.", "2000."));

	fitAstigmatism = parser.checkOption("--legacy_astig", 
						"Estimate independent per-particle astigmatism (from RELION 3.0)");

	kmin = textToFloat(parser.getOption("--kmin_defocus",
						"Inner freq. threshold for defocus estimation [Angst]", "30.0"));

	regDefocusSigma = textToDouble(parser.getOption("--reg_defocus_sigma",
						"Empirical-Bayes spatial defocus plane prior std. dev. [Angst] (<0 = OFF; 0 = auto from ice thickness if --reg_defocus_use_tilt_prior else 300 A; recommended 200-400).", "-1"));

	regDefocusPlane = parser.checkOption("--reg_defocus_plane",
						"Constrain per-particle defocus to a joint 2D micrograph tilt plane (mutually exclusive with --reg_defocus_sigma >= 0).");

	regDefocusMinParticles = textToInteger(parser.getOption("--reg_defocus_min_particles",
						"Minimum valid particles per micrograph to fit a 2D defocus plane (paired with Kish N_eff >= 5.0).", "6"));

	regDefocusUseTiltPrior = parser.checkOption("--reg_defocus_use_tilt_prior",
						"Use CTFFIND 5.0.2 micrograph tilt angle/axis as slope prior (and ice thickness for --reg_defocus_sigma 0).");
}

void DefocusEstimator::init(
		int verb, int nr_omp_threads,
		bool debug, bool diag, std::string outPath,
		ReferenceMap *reference, ObservationModel *obsModel,
		bool write_temp_files)
{
	this->verb = verb;
	this->nr_omp_threads = nr_omp_threads;

	this->debug = debug;
	this->diag = diag;
	this->write_temp_files = write_temp_files;
	this->outPath = outPath;

	this->reference = reference;
	this->obsModel = obsModel;

	angpix = obsModel->getPixelSizes();
	obsModel->getBoxSizes(s, sh);

	freqWeights.resize(angpix.size());

	for (int i = 0; i < (int)angpix.size(); i++)
	{
		freqWeights[i] = reference->getHollowWeight(kmin, s[i], angpix[i]);
	}

	if (!ModularCtfOptimisation::validateModeString(fittingMode))
	{
		REPORT_ERROR_STR("DefocusEstimator::init: illegal fitting mode string: " << fittingMode);
	}

	if (!std::isfinite(regDefocusSigma))
	{
		REPORT_ERROR("DefocusEstimator::init: --reg_defocus_sigma must be finite.");
	}
	if (regDefocusSigma > 0.0 && !(regDefocusSigma * regDefocusSigma > 0.0))
	{
		REPORT_ERROR("DefocusEstimator::init: --reg_defocus_sigma is too small (sigma^2 underflows to zero).");
	}
	if (regDefocusPlane && regDefocusSigma >= 0.0)
	{
		REPORT_ERROR("DefocusEstimator::init: --reg_defocus_plane and --reg_defocus_sigma >= 0 are mutually exclusive.");
	}
	if (regDefocusMinParticles < 1)
	{
		REPORT_ERROR("DefocusEstimator::init: --reg_defocus_min_particles must be >= 1.");
	}

	regSoftEffective = false;
	regPlaneEffective = false;
	const bool regRequested = regDefocusPlane || (regDefocusSigma >= 0.0);

	if (regRequested)
	{
		if (bruteForceOnly)
		{
			if (verb > 0)
			{
				std::cerr << "WARNING: --reg_defocus_sigma / --reg_defocus_plane is ignored because --bf_only skips L-BFGS CTF refinement." << std::endl;
			}
		}
		else if (fittingMode[1] == 'f')
		{
			if (verb > 0)
			{
				std::cerr << "NOTE: Defocus is fixed (--fit_mode " << fittingMode
				          << "); spatial defocus regularization (--reg_defocus_sigma / --reg_defocus_plane) has no effect." << std::endl;
			}
		}
		else if (regDefocusSigma >= 0.0)
		{
			if (fittingMode[1] != 'p')
			{
				if (verb > 0)
				{
					std::cerr << "NOTE: --reg_defocus_sigma requires per-particle defocus ('p' in 2nd position of --fit_mode, got '"
					          << fittingMode << "'); soft defocus regularization has no effect." << std::endl;
				}
			}
			else
			{
				regSoftEffective = true;
				if (bruteForcePost && verb > 0)
				{
					std::cerr << "WARNING: --bf1 performs an unregularized brute-force defocus search AFTER L-BFGS refinement and will overwrite regularized defocus values." << std::endl;
				}
			}
		}
		else if (regDefocusPlane)
		{
			regPlaneEffective = true;
			if (bruteForcePost && verb > 0)
			{
				std::cerr << "WARNING: --bf1 performs an unregularized brute-force defocus search AFTER L-BFGS refinement and will overwrite hard-plane defocus values." << std::endl;
			}
		}
	}
	else if (regDefocusUseTiltPrior && verb > 0)
	{
		std::cerr << "NOTE: --reg_defocus_use_tilt_prior has no effect unless --reg_defocus_sigma >= 0 or --reg_defocus_plane is enabled." << std::endl;
	}

	activeByGroup = ModularCtfOptimisation::buildActivePixels(obsModel, freqWeights);
	
	if (verb > 0)
	{
		std::vector<std::string> names{"per particle (p)", "per micrograph (m)", "fixed (f)" };
		
		std::vector<ModularCtfOptimisation::Mode> modes = ModularCtfOptimisation::decodeModes(fittingMode);
		
		std::cout << " + Defocus fitting-mode string: " << fittingMode << "\n";
		std::cout << "     => Estimating:" << "\n";
		std::cout << "            phase-shift:     " << names[(int)modes[ModularCtfOptimisation::Phase]] << "\n";
		std::cout << "            defocus:         " << names[(int)modes[ModularCtfOptimisation::Defocus]] << "\n";
		std::cout << "            astigmatism:     " << names[(int)modes[ModularCtfOptimisation::Astigmatism1]] << "\n";
		std::cout << "            sph. aberration: " << names[(int)modes[ModularCtfOptimisation::SphericalAberration]] << "\n";
		std::cout << "            B/Scale factors: " << names[(int)modes[ModularCtfOptimisation::BFactor]] << std::endl;

		if (regSoftEffective)
		{
			std::cout << " + Spatial defocus regularization: Empirical-Bayes soft tilt-plane prior (sigma_z = ";
			if (regDefocusSigma == 0.0)
				std::cout << (regDefocusUseTiltPrior ? "auto-ice [150-600 A], fallback 300 A" : "300 A");
			else
				std::cout << regDefocusSigma << " A";
			std::cout << ", min_particles = " << regDefocusMinParticles
			          << ", use_tilt_prior = " << (regDefocusUseTiltPrior ? "yes" : "no") << ")" << std::endl;
		}
		else if (regPlaneEffective)
		{
			std::cout << " + Spatial defocus regularization: Joint hard 2D tilt-plane fit (min_particles = "
			          << regDefocusMinParticles
			          << ", use_tilt_prior = " << (regDefocusUseTiltPrior ? "yes" : "no") << ")" << std::endl;
		}
	}

	ready = true;
}

std::string DefocusEstimator::getEffectiveFittingMode() const
{
	if (regPlaneEffective && fittingMode.size() == 5)
	{
		std::string eff = fittingMode;
		eff[1] = 'p';
		return eff;
	}
	return fittingMode;
}

bool DefocusEstimator::isScalePerMicrograph() const
{
	if (bruteForceOnly || !ModularCtfOptimisation::validateModeString(fittingMode))
		return false;
	const std::vector<ModularCtfOptimisation::Mode> modes = ModularCtfOptimisation::decodeModes(fittingMode);
	return modes[ModularCtfOptimisation::ScaleFactor] == ModularCtfOptimisation::PerMicrograph;
}

void DefocusEstimator::runDefocusOptimisation(
		ModularCtfOptimisation& mco,
		MetaDataTable& mdt,
		std::vector<double>& x0)
{
	// Default path (100% bit-exact with stock / Wave 10 when regularization is OFF)
	if (!regSoftEffective && !regPlaneEffective)
	{
		std::vector<double> x;
		if (!trySolveDecoupledDefocus1DOnGpu(mco, x0, nullptr, nullptr, max_iters, debug, "MLE", x))
		{
			x = LBFGS::optimize(x0, mco, debug, max_iters, 1e-9);
		}
		mco.writeToTable(x);
		return;
	}

	// Stage 1: Standard unregularized fit (GPU-resident 1D solver for decoupled fpfff, else L-BFGS)
	std::vector<double> x1;
	if (!trySolveDecoupledDefocus1DOnGpu(mco, x0, nullptr, nullptr, max_iters, debug, "Stage1", x1))
	{
		x1 = LBFGS::optimize(x0, mco, debug, max_iters, 1e-9);
	}
	const int pc = mco.getParticleCount();
	if (pc <= 0 || (regPlaneEffective && pc == 1))
	{
		mco.writeToTable(x1);
		return;
	}

	// Stage 1 empirical-Bayes Godambe/sandwich diagnostics over host compact arrays
	std::vector<double> E, H, V, K1, Weff, Weff2;
	mco.computeStage1DefocusDiagnostics(x1, E, H, V, K1, Weff, Weff2);

	// Optional opt-in CTFFIND 5.0.2 ice thickness & tilt prior
	bool hasValidIce = false;
	double iceThickness = 0.0;
	if (regDefocusUseTiltPrior && mdt.containsLabel(EMDL_MICROGRAPH_ICE_THICKNESS))
	{
		std::vector<double> iceVals;
		iceVals.reserve(pc);
		for (int p = 0; p < pc; p++)
		{
			RFLOAT val = 0.0;
			if (mdt.getValue(EMDL_MICROGRAPH_ICE_THICKNESS, val, p) && std::isfinite(val) && val > 0.0)
			{
				iceVals.push_back(static_cast<double>(val));
			}
		}
		if (!iceVals.empty())
		{
			std::sort(iceVals.begin(), iceVals.end());
			const size_t n = iceVals.size();
			iceThickness = (n % 2 == 1) ? iceVals[n / 2] : 0.5 * (iceVals[n / 2 - 1] + iceVals[n / 2]);
			hasValidIce = true;
		}
	}

	bool hasValidTilt = false;
	double a0 = 0.0, b0 = 0.0;
	if (regDefocusUseTiltPrior &&
	    mdt.containsLabel(EMDL_MICROGRAPH_TILT_ANGLE) &&
	    mdt.containsLabel(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION))
	{
		for (int p = 0; p < pc; p++)
		{
			RFLOAT tAng = 0.0, tAxis = 0.0;
			if (mdt.getValue(EMDL_MICROGRAPH_TILT_ANGLE, tAng, p) &&
			    mdt.getValue(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION, tAxis, p) &&
			    std::isfinite(tAng) && std::isfinite(tAxis) &&
			    std::fabs(static_cast<double>(tAng)) <= 65.0)
			{
				const double radAng  = DEG2RAD(static_cast<double>(tAng));
				const double radAxis = DEG2RAD(static_cast<double>(tAxis));
				const double tanAng  = std::tan(radAng);
				// Exact verified CTFFIND 5.0.2 / cisTEM sign convention (both '+' signs)
				a0 = std::sin(radAxis) * tanAng;
				b0 = std::cos(radAxis) * tanAng;
				if (std::isfinite(a0) && std::isfinite(b0))
				{
					hasValidTilt = true;
				}
				break;
			}
		}
	}

	double sigma_z = 300.0;
	if (regSoftEffective)
	{
		if (regDefocusSigma > 0.0)
		{
			sigma_z = regDefocusSigma;
		}
		else
		{
			sigma_z = (regDefocusUseTiltPrior && hasValidIce)
				? std::clamp(0.5 * iceThickness, 150.0, 600.0)
				: 300.0;
		}
	}
	else
	{
		sigma_z = (regDefocusUseTiltPrior && hasValidIce)
			? std::clamp(0.5 * iceThickness, 150.0, 600.0)
			: 300.0;
	}

	// Per-particle physical coordinates (X_p, Y_p) in Angstroms
	const bool hasCoords = mdt.containsLabel(EMDL_IMAGE_COORD_X) && mdt.containsLabel(EMDL_IMAGE_COORD_Y);
	const std::vector<int>& partOg = mco.getPartOg();
	std::vector<double> X(pc, 0.0), Y(pc, 0.0);
	std::vector<unsigned char> coords_valid(pc, 0);
	if (hasCoords)
	{
		for (int p = 0; p < pc; p++)
		{
			RFLOAT cx = 0.0, cy = 0.0;
			if (mdt.getValue(EMDL_IMAGE_COORD_X, cx, p) &&
			    mdt.getValue(EMDL_IMAGE_COORD_Y, cy, p) &&
			    std::isfinite(cx) && std::isfinite(cy))
			{
				const double s_coord = getCoordPixelSize(mdt, obsModel, p, partOg[p]);
				X[p] = static_cast<double>(cx) * s_coord;
				Y[p] = static_cast<double>(cy) * s_coord;
				if (std::isfinite(X[p]) && std::isfinite(Y[p]))
				{
					coords_valid[p] = 1;
				}
			}
		}
	}

	// Noise variance calibration with [0.25, 4.0] * median clamp
	std::vector<double> sigma2_raw(pc, 0.0);
	std::vector<double> sigma2_for_median;
	sigma2_for_median.reserve(pc);
	for (int p = 0; p < pc; p++)
	{
		if (Weff[p] > 0.0 && std::isfinite(Weff[p]) && std::isfinite(E[p]))
		{
			const double s2 = std::max(E[p], 0.0) / Weff[p];
			if (std::isfinite(s2))
			{
				sigma2_raw[p] = s2;
				sigma2_for_median.push_back(s2);
			}
		}
	}

	double med_sigma2 = 0.0;
	if (!sigma2_for_median.empty())
	{
		std::sort(sigma2_for_median.begin(), sigma2_for_median.end());
		const size_t n = sigma2_for_median.size();
		med_sigma2 = (n % 2 == 1)
			? sigma2_for_median[n / 2]
			: 0.5 * (sigma2_for_median[n / 2 - 1] + sigma2_for_median[n / 2]);
	}

	if (regSoftEffective && !(med_sigma2 > 0.0 && std::isfinite(med_sigma2)))
	{
		// Zero/invalid noise variance median: Stage 1 MLE is already exact or uncalibratable -> skip prior cleanly
		mco.writeToTable(x1);
		return;
	}

	std::vector<double> z1(pc, 0.0);
	std::vector<double> tilde_sigma2(pc, 0.0);
	std::vector<double> W(pc, 0.0);
	std::vector<unsigned char> valid(pc, 0);

	const double sigma_z2 = sigma_z * sigma_z;
	int N_valid = 0;
	double sumW = 0.0;
	double sumW2 = 0.0;

	for (int p = 0; p < pc; p++)
	{
		if (K1[p] > 0.0 && std::isfinite(K1[p]))
		{
			z1[p] = -mco.getParamValue(ModularCtfOptimisation::Defocus, x1, p) / K1[p];
		}

		if (Weff[p] > 0.0 && std::isfinite(Weff[p]) &&
		    std::isfinite(E[p]) && std::isfinite(H[p]) && std::isfinite(V[p]) &&
		    K1[p] > 0.0 && std::isfinite(K1[p]))
		{
			const double hat_s2 = (med_sigma2 > 0.0)
				? std::clamp(sigma2_raw[p], 0.25 * med_sigma2, 4.0 * med_sigma2)
				: std::max(0.0, sigma2_raw[p]);

			double bar_f = (H[p] > 0.0) ? (V[p] / H[p]) : (Weff2[p] / Weff[p]);
			if (!std::isfinite(bar_f) || bar_f < 0.0)
			{
				bar_f = 0.0;
			}

			const double ts2 = hat_s2 * bar_f;
			tilde_sigma2[p] = std::isfinite(ts2) ? ts2 : 0.0;

			const double denom = 2.0 * tilde_sigma2[p] + H[p] * sigma_z2;
			if (H[p] > 0.0 && denom > 0.0 && std::isfinite(denom))
			{
				W[p] = H[p] / denom;
			}

			if (coords_valid[p] && W[p] > 0.0 && std::isfinite(W[p]) && std::isfinite(z1[p]))
			{
				valid[p] = 1;
				N_valid++;
				sumW += W[p];
				sumW2 += W[p] * W[p];
			}
		}
	}

	const double N_eff = (sumW2 > 0.0) ? ((sumW * sumW) / sumW2) : 0.0;

	// Stage 2: Deterministic convex Huber IRLS centered at W_p-weighted centroid
	double X_bar = 0.0, Y_bar = 0.0;
	if (sumW > 0.0)
	{
		for (int p = 0; p < pc; p++)
		{
			if (!valid[p]) continue;
			X_bar += W[p] * X[p];
			Y_bar += W[p] * Y[p];
		}
		X_bar /= sumW;
		Y_bar /= sumW;
	}

	std::vector<double> dX(pc, 0.0), dY(pc, 0.0);
	for (int p = 0; p < pc; p++)
	{
		if (coords_valid[p])
		{
			dX[p] = X[p] - X_bar;
			dY[p] = Y[p] - Y_bar;
		}
	}

	enum PlaneFitState { PlaneNone = 0, PlaneFull2D = 1, PlaneFixedTilt1D = 2 };
	PlaneFitState planeState = PlaneNone;
	double a = 0.0, b = 0.0, c = 0.0;
	const double delta = 1.5 * sigma_z;
	constexpr double lambda_s = 1.0;
	const double maxSlope = std::tan(DEG2RAD(65.0));

	if (hasCoords && N_valid >= regDefocusMinParticles && N_eff >= 5.0)
	{
		double a_fit = 0.0, b_fit = 0.0, c_fit = 0.0;
		const double prior_a = (regDefocusUseTiltPrior && hasValidTilt) ? a0 : 0.0;
		const double prior_b = (regDefocusUseTiltPrior && hasValidTilt) ? b0 : 0.0;
		if (fitHuberPlane2D(dX, dY, z1, W, valid, delta, lambda_s, prior_a, prior_b, a_fit, b_fit, c_fit) &&
		    std::hypot(a_fit, b_fit) <= maxSlope)
		{
			a = a_fit;
			b = b_fit;
			c = c_fit;
			planeState = PlaneFull2D;
		}
	}
	if (planeState == PlaneNone && hasCoords && regDefocusUseTiltPrior && hasValidTilt && N_valid >= 2 && sumW > 0.0)
	{
		double c_fit = 0.0;
		if (fitHuberIntercept1D(dX, dY, z1, W, valid, delta, a0, b0, c_fit))
		{
			a = a0;
			b = b0;
			c = c_fit;
			planeState = PlaneFixedTilt1D;
		}
	}

	// Stage 3A: Empirical-Bayes Soft Tilt-Plane Prior
	if (regSoftEffective)
	{
		if (planeState == PlaneNone)
		{
			mco.writeToTable(x1);
			return;
		}

		std::vector<double> priorDzPlane(pc, 0.0);
		std::vector<double> priorAlpha(pc, 0.0);
		bool anyPriorActive = false;

		for (int p = 0; p < pc; p++)
		{
			if (!coords_valid[p] || !(Weff[p] > 0.0) || !(K1[p] > 0.0) || !(tilde_sigma2[p] > 0.0))
				continue;

			const double z_plane = a * dX[p] + b * dY[p] + c;
			const double dz_plane = -K1[p] * z_plane;
			const double alpha = (2.0 * tilde_sigma2[p]) / (K1[p] * K1[p] * sigma_z2);
			if (std::isfinite(dz_plane) && std::isfinite(alpha) && alpha > 0.0)
			{
				priorDzPlane[p] = dz_plane;
				priorAlpha[p] = alpha;
				anyPriorActive = true;
			}
		}

		if (!anyPriorActive)
		{
			mco.writeToTable(x1);
			return;
		}

		mco.setDefocusPrior(priorDzPlane, priorAlpha);

		// Basin-escape check: initialize each particle at whichever of dz_stage1 or priorDzPlane[p]
		// achieves lower regularized 1D cost
		std::vector<double> x_init = x1;
		const int dzOff = mco.getParamOffset(ModularCtfOptimisation::Defocus);
		const int fast_mode = getCtfRegFastMode();
		if (fast_mode >= 1)
		{
			std::vector<double> cost_pl;
			mco.evaluateParticles1DCost(x1, priorDzPlane, priorAlpha, cost_pl);

			double max_s1_rel = 0.0;
			for (int p = 0; p < pc; p++)
			{
				if (priorAlpha[p] > 0.0)
				{
					const double dz_stage1 = x1[dzOff + p];
					const double dz_plane  = priorDzPlane[p];
					const double diff      = dz_stage1 - dz_plane;
					const double cost_s1   = E[p] + 0.5 * priorAlpha[p] * diff * diff;
					if (fast_mode == 2)
					{
						const double ref_s1 = mco.evaluateParticle1DCost(p, x1, dz_stage1);
						const double ad = std::fabs(cost_s1 - ref_s1);
						const double rel = ad / std::max(1e-30, std::fabs(ref_s1));
						if (!std::isfinite(ad) || ad > 1e-18 + 1e-10 * std::fabs(ref_s1))
						{
							REPORT_ERROR("RELION_CTF_REG_FAST=2 self-check FAILED in cost_s1 reuse: rel=" + std::to_string(rel));
						}
						if (rel > max_s1_rel) max_s1_rel = rel;
					}
					if (cost_pl[p] < cost_s1)
					{
						x_init[dzOff + p] = dz_plane;
					}
				}
			}
			if (fast_mode == 2)
			{
				static std::atomic<int> s1_checks(0);
				if (s1_checks.fetch_add(1, std::memory_order_relaxed) < 4)
				{
					std::cout << " [RELION_CTF_REG_FAST=2] PASS Stage3A cost_s1 reuse (pc=" << pc
					          << ", max_rel=" << max_s1_rel << ")" << std::endl;
				}
			}
		}
		else
		{
			#pragma omp parallel for schedule(static) num_threads(nr_omp_threads)
			for (int p = 0; p < pc; p++)
			{
				if (priorAlpha[p] > 0.0)
				{
					const double dz_stage1 = x1[dzOff + p];
					const double dz_plane  = priorDzPlane[p];
					const double cost_s1   = mco.evaluateParticle1DCost(p, x1, dz_stage1);
					const double cost_pl   = mco.evaluateParticle1DCost(p, x1, dz_plane);
					if (cost_pl < cost_s1)
					{
						x_init[dzOff + p] = dz_plane;
					}
				}
			}
		}

		std::vector<double> x3;
		if (!trySolveDecoupledDefocus1DOnGpu(
				mco, x_init, priorDzPlane.data(), priorAlpha.data(), max_iters, debug, "Stage3A", x3))
		{
			// Scale-invariant L-BFGS stopping tolerance: because obs is normalized by 1/s^2,
			// on large boxes (352-512 px) the initial Stage 3 prior gradient can have
			// ||g|| / ||x|| ~ 1e-10 < 1e-9, causing liblbfgs to exit on iter 0 with
			// LBFGS_ALREADY_MINIMIZED. Scaling eps relative to ||g(x_init)|| / ||x_init||
			// guarantees >= 1e4x gradient reduction independent of box size and sigma_z.
			double stage3_eps = 1e-9;
			double f_init = 0.0;
			std::vector<double> g_init(x_init.size(), 0.0);
			{
				f_init = mco.gradAndValue(x_init, g_init);
				double g2 = 0.0, x2 = 0.0;
				for (size_t i = 0; i < x_init.size(); i++)
				{
					g2 += g_init[i] * g_init[i];
					x2 += x_init[i] * x_init[i];
				}
				const double g0_norm = std::sqrt(g2);
				const double x0_norm = std::max(1.0, std::sqrt(x2));
				if (g0_norm > 0.0 && std::isfinite(g0_norm))
				{
					stage3_eps = std::min(1e-9, std::max(1e-14, 1e-4 * (g0_norm / x0_norm)));
				}
			}

			if (fast_mode >= 1)
			{
				struct CachedInitOptimisation : public FastDifferentiableOptimization
				{
					const ModularCtfOptimisation& base;
					const std::vector<double>& x0_ref;
					double f0_val;
					const std::vector<double>& g0_ref;
					mutable bool consumed;

					CachedInitOptimisation(
						const ModularCtfOptimisation& b,
						const std::vector<double>& x0,
						double f0,
						const std::vector<double>& g0)
						: base(b), x0_ref(x0), f0_val(f0), g0_ref(g0), consumed(false) {}

					double gradAndValue(const std::vector<double>& x, std::vector<double>& gradDest) const override
					{
						if (!consumed && x.size() == x0_ref.size() &&
						    std::equal(x.begin(), x.end(), x0_ref.begin()))
						{
							consumed = true;
							gradDest = g0_ref;
							return f0_val;
						}
						consumed = true;
						return base.gradAndValue(x, gradDest);
					}
				};

				CachedInitOptimisation cachedOpt(mco, x_init, f_init, g_init);
				x3 = LBFGS::optimize(x_init, cachedOpt, debug, max_iters, stage3_eps, 1e-12);
			}
			else
			{
				x3 = LBFGS::optimize(x_init, mco, debug, max_iters, stage3_eps, 1e-12);
			}
		}
		mco.clearDefocusPrior();
		mco.writeToTable(x3);
		return;
	}

	// Stage 3B: Joint Hard-Plane Mode (--reg_defocus_plane)
	if (planeState == PlaneFull2D)
	{
		PlaneCtfOptimisation planeOpt(mco, dX, dY, /*fitSlope=*/true);
		std::vector<double> u0 = planeOpt.pack(a, b, c, x1);
		std::vector<double> u_opt = LBFGS::optimize(u0, planeOpt, debug, max_iters, 1e-9);

		double a_opt = 0.0, b_opt = 0.0, c_opt = 0.0;
		planeOpt.extractPlaneCoeffs(u_opt, a_opt, b_opt, c_opt);
		if (std::isfinite(a_opt) && std::isfinite(b_opt) && std::isfinite(c_opt) &&
		    std::hypot(a_opt, b_opt) <= maxSlope)
		{
			std::vector<double> x_out;
			planeOpt.unpack(u_opt, x_out);
			mco.writeToTable(x_out);
			return;
		}
	}
	else if (planeState == PlaneFixedTilt1D)
	{
		PlaneCtfOptimisation planeOpt(mco, dX, dY, /*fitSlope=*/false, a, b);
		std::vector<double> u0 = planeOpt.pack(a, b, c, x1);
		std::vector<double> u_opt = LBFGS::optimize(u0, planeOpt, debug, max_iters, 1e-9);

		std::vector<double> x_out;
		planeOpt.unpack(u_opt, x_out);
		mco.writeToTable(x_out);
		return;
	}

	// Sparse / missing-coordinate / slope-rejected fallback for --reg_defocus_plane:
	// 1-DOF constant micrograph defocus jointly optimized with all active non-defocus parameters
	double c_init = 0.0;
	double w_c_sum = 0.0, wz_c_sum = 0.0;
	double u_c_sum = 0.0;
	int u_c_cnt = 0;
	for (int p = 0; p < pc; p++)
	{
		if (K1[p] > 0.0 && std::isfinite(z1[p]))
		{
			if (W[p] > 0.0 && std::isfinite(W[p]))
			{
				w_c_sum += W[p];
				wz_c_sum += W[p] * z1[p];
			}
			u_c_sum += z1[p];
			u_c_cnt++;
		}
	}
	if (w_c_sum > 0.0)
	{
		c_init = wz_c_sum / w_c_sum;
	}
	else if (u_c_cnt > 0)
	{
		c_init = u_c_sum / static_cast<double>(u_c_cnt);
	}

	std::vector<double> zeros(pc, 0.0);
	PlaneCtfOptimisation constOpt(mco, zeros, zeros, /*fitSlope=*/false, 0.0, 0.0);
	std::vector<double> u0 = constOpt.pack(0.0, 0.0, c_init, x1);
	std::vector<double> u_opt = LBFGS::optimize(u0, constOpt, debug, max_iters, 1e-9);
	std::vector<double> x_out;
	constOpt.unpack(u_opt, x_out);
	mco.writeToTable(x_out);
}

void DefocusEstimator::processMicrograph(
		long g, MetaDataTable& mdt,
		const std::vector<Image<Complex>>& obs,
		const std::vector<Image<Complex>>& pred)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: DefocusEstimator::processMicrograph: DefocusEstimator not initialized.");
	}

	if (bruteForcePre || bruteForceOnly) 
	{
		bruteForceFit(g, mdt, obs, pred, "pre");
	}
		
	if (!bruteForceOnly)
	{
		const std::string optMode = getEffectiveFittingMode();
		ModularCtfOptimisation mco(
			mdt, obsModel, obs, pred, freqWeights, optMode, nr_omp_threads, &activeByGroup);
		std::vector<double> x0 = mco.encodeInitial();

		if (!x0.empty())
		{
			ScopedTlsGpuCtx gpu_scope(nullptr);
			runDefocusOptimisation(mco, mdt, x0);
		}
			
		if (bruteForcePost) 
		{
			bruteForceFit(g, mdt, obs, pred, "post");
		}
	}

	// Output a diagnostic Postscript file (always written, needed for logfile.pdf)
	writeEPS(mdt);

	// Write out per-micrograph STAR file only when disk-backed mode is enabled
	if (write_temp_files)
	{
		std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);
		mdt.write(outRoot + "_defocus_fit.star");
	}
}

void DefocusEstimator::processMicrographCompact(
		long g, MetaDataTable& mdt,
		const std::vector<int>& partOg,
		const std::vector<size_t>& partOffsets,
		std::vector<double>&& compactP2,
		std::vector<double>&& compactOP,
		std::vector<double>&& partO2Sum,
		CudaCtfRefineContext* gpuCtx,
		const std::vector<Image<Complex>>* obsOpt,
		const std::vector<Image<Complex>>* predOpt)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: DefocusEstimator::processMicrographCompact: DefocusEstimator not initialized.");
	}

	if (bruteForcePre || bruteForceOnly)
	{
		if (!obsOpt || !predOpt)
			REPORT_ERROR("ERROR: DefocusEstimator::processMicrographCompact: brute-force requires full obs/pred.");
		bruteForceFit(g, mdt, *obsOpt, *predOpt, "pre");
	}

	if (!bruteForceOnly)
	{
		const std::string optMode = getEffectiveFittingMode();
		ModularCtfOptimisation mco(
			mdt, obsModel, activeByGroup, partOg, partOffsets,
			std::move(compactP2), std::move(compactOP), std::move(partO2Sum),
			optMode, nr_omp_threads, gpuCtx);
		std::vector<double> x0 = mco.encodeInitial();

		if (!x0.empty())
		{
			ScopedTlsGpuCtx gpu_scope(gpuCtx);
			runDefocusOptimisation(mco, mdt, x0);
		}

		if (bruteForcePost)
		{
			if (!obsOpt || !predOpt)
				REPORT_ERROR("ERROR: DefocusEstimator::processMicrographCompact: bruteForcePost requires full obs/pred.");
			bruteForceFit(g, mdt, *obsOpt, *predOpt, "post");
		}
	}

	writeEPS(mdt);

	if (write_temp_files)
	{
		std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);
		mdt.write(outRoot + "_defocus_fit.star");
	}
}

void DefocusEstimator::writeEPS(const MetaDataTable& mdt)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: DefocusEstimator::writeEPS: DefocusEstimator not initialized.");
	}

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	FileName fn_eps = outRoot + "_ctf-refine_fit.eps";

	CPlot2D plot2D(fn_eps);
	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(600);
	plot2D.SetDrawLegend(false);
	plot2D.SetFlipY(true);

	RFLOAT min_defocus = 99.e10;
	RFLOAT max_defocus = -99.e10;

	const int pc = mdt.numberOfObjects();

	for (int p = 0; p < pc; p++)
	{
		RFLOAT defU, defV;
		mdt.getValue(EMDL_CTF_DEFOCUSU, defU, p);
		mdt.getValue(EMDL_CTF_DEFOCUSV, defV, p);
		defU = (defU + defV) / 2.;

		min_defocus = XMIPP_MIN(min_defocus, defU);
		max_defocus = XMIPP_MAX(max_defocus, defU);
	}

	for (int p = 0; p < pc; p++)
	{
		RFLOAT defU, defV;
		RFLOAT xcoor, ycoor;

		mdt.getValue(EMDL_IMAGE_COORD_X, xcoor, p);
		mdt.getValue(EMDL_IMAGE_COORD_Y, ycoor, p);
		mdt.getValue(EMDL_CTF_DEFOCUSU, defU, p);
		mdt.getValue(EMDL_CTF_DEFOCUSV, defV, p);

		defU = (defU + defV) / 2.;

		RFLOAT val  = (defU - min_defocus) / (max_defocus - min_defocus);
		const RFLOAT eps = 1e-10;
		if (max_defocus - min_defocus < eps) val = 0.5; // to avoid NaN in color

		CDataSet dataSet;

		dataSet.SetDrawMarker(true);
		dataSet.SetDrawLine(false);
		dataSet.SetMarkerSize(10);
		dataSet.SetDatasetColor(val, 0.8 * val, 1.0 - val);

		CDataPoint point(xcoor, ycoor);

		dataSet.AddDataPoint(point);

		plot2D.AddDataSet(dataSet);
	}

	char title[256];
	snprintf(title, 255, "Defocus range from blue to orange: %.0f A", max_defocus - min_defocus);
	plot2D.SetXAxisTitle(title);

	plot2D.OutputPostScriptPlot(fn_eps);
}

bool DefocusEstimator::isFinished(const MetaDataTable &mdt)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: DefocusEstimator::isFinished: DefocusEstimator not initialized.");
	}

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	return exists(outRoot + "_defocus_fit.star");
}

void DefocusEstimator::bruteForceFit(
		long g, MetaDataTable &mdt, 
		const std::vector<Image<Complex> > &obs, 
		const std::vector<Image<Complex> > &pred,
		std::string tag)
{
	long pc = obs.size();
	
	std::stringstream stsg;
	stsg << g;
	
	if (diag)
	{
		std::ofstream ofst(outPath+"diag_m"+stsg.str()+"_bf-defocus-"+tag+"_cost.dat");
		std::ofstream ofsto(outPath+"diag_m"+stsg.str()+"_bf-defocus-"+tag+"_opt.dat");

		for (long p = 0; p < pc; p++)
		{
			const int og = obsModel->getOpticsGroup(mdt, p);
			
			CTF ctf0;
			ctf0.readByGroup(mdt, obsModel, p);

			std::vector<d2Vector> cost = DefocusHelper::diagnoseDefocus(
				pred[p], obs[p], freqWeights[og],
				ctf0, angpix[og], defocusRange, 100, nr_omp_threads);

			double cMin = cost[0][1];
			double dOpt = cost[0][0];

			for (int i = 0; i < cost.size(); i++)
			{
				ofst << cost[i][0] << " " << cost[i][1] << "\n";

				if (cost[i][1] < cMin)
				{
					cMin = cost[i][1];
					dOpt = cost[i][0];
				}
			}

			ofsto << dOpt << " " << cMin << "\n";

			ofst << "\n";
		}
	}

	// Buffer per-particle results inside OpenMP and commit serially to eliminate MetaDataTable::setValue race
	std::vector<double> outU(pc, 0.0), outV(pc, 0.0), outPhi(pc, 0.0);

	// Parallel loop over all particles in this micrograph
	#pragma omp parallel for num_threads(nr_omp_threads)
	for (long p = 0; p < pc; p++)
	{
		const int og = obsModel->getOpticsGroup(mdt, p);

		CTF ctf0;
		ctf0.readByGroup(mdt, obsModel, p);

		if (fitAstigmatism)
		{
			double u, v, phi;
			DefocusHelper::findAstigmatismNM(
				pred[p], obs[p], freqWeights[og], ctf0,
				angpix[og], &u, &v, &phi);

			outU[p] = u;
			outV[p] = v;
			outPhi[p] = phi;
		}
		else
		{
			double u, v;
			DefocusHelper::findDefocus1D(
				pred[p], obs[p], freqWeights[og], ctf0,
				angpix[og], &u, &v, defocusRange);

			outU[p] = u;
			outV[p] = v;
		}
	}

	for (long p = 0; p < pc; p++)
	{
		mdt.setValue(EMDL_CTF_DEFOCUSU, outU[p], p);
		mdt.setValue(EMDL_CTF_DEFOCUSV, outV[p], p);
		if (fitAstigmatism)
		{
			mdt.setValue(EMDL_CTF_DEFOCUS_ANGLE, outPhi[p], p);
		}
	}
}
