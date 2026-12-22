#include "modular_ctf_optimisation.h"
#include <src/jaz/optics/magnification_helper.h>
#include <src/ctf.h>
#include <src/macros.h>
#include <src/acc/settings.h>
#include <src/acc/cuda/cuda_ctf_refine.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <omp.h>

using namespace gravis;

namespace
{

constexpr int kSparseBlockSize = 256;

template <bool HasAberr, bool BfZero>
inline void evalCompactRange(
	int k_start, int k_end,
	const double * __restrict__ xu2,
	const double * __restrict__ yu2,
	const double * __restrict__ two_xuyu,
	const double * __restrict__ u4,
	const double * __restrict__ goff,
	const double * __restrict__ p2_arr,
	const double * __restrict__ op_arr,
	double ph, double dz_p_a1, double a2, double dz_m_a1, double cs, double bf, double kf,
	double &e_out,
	double &g_ph_out, double &g_dz_out, double &g_a1_out, double &g_a2_out,
	double &g_cs_out, double &g_bf_out, double &g_kf_out)
{
	double e_sum = 0.0;
	double g_ph = 0.0, g_dz = 0.0, g_a1 = 0.0, g_a2 = 0.0;
	double g_cs = 0.0, g_bf = 0.0, g_kf = 0.0;
	const double neg_bf_4 = -0.25 * bf;

	for (int k = k_start; k < k_end; k++)
	{
		const double x2  = xu2[k];
		const double y2  = yu2[k];
		const double xy2 = two_xuyu[k];
		const double u4k = u4[k];
		const double u2  = x2 + y2;

		double gamma = ph + dz_p_a1 * x2 + a2 * xy2 + dz_m_a1 * y2 + cs * u4k;
		if constexpr (HasAberr)
		{
			gamma += goff[k];
		}

		double sg, cg;
		SINCOS(gamma, &sg, &cg);

		const double env = BfZero ? 1.0 : exp(neg_bf_4 * u2);
		const double wave = -sg;
		const double kf_env = kf * env;
		const double ctfVal = kf_env * wave;

		const double p2 = p2_arr[k];
		const double op = op_arr[k];

		e_sum += ctfVal * (ctfVal * p2 - 2.0 * op);

		const double dE_dCtfVal = 2.0 * (ctfVal * p2 - op);
		const double dE_dGamma  = dE_dCtfVal * kf_env * (-cg);

		g_ph += dE_dGamma;
		g_dz += dE_dGamma * u2;
		g_a1 += dE_dGamma * (x2 - y2);
		g_a2 += dE_dGamma * xy2;
		g_cs += dE_dGamma * u4k;
		g_bf += dE_dCtfVal * ctfVal * (-0.25 * u2);
		g_kf += dE_dCtfVal * env * wave;
	}

	e_out    = e_sum;
	g_ph_out = g_ph;
	g_dz_out = g_dz;
	g_a1_out = g_a1;
	g_a2_out = g_a2;
	g_cs_out = g_cs;
	g_bf_out = g_bf;
	g_kf_out = g_kf;
}

inline void dispatchCompactRange(
	bool hasAberr, bool bfZero,
	int k_start, int k_end,
	const ModularCtfOptimisation::ActivePixelsByGroup &ap,
	const double *p2_arr, const double *op_arr,
	double ph, double dz, double a1, double a2, double cs, double bf, double kf,
	double &e_out, double g_out[ModularCtfOptimisation::CtfParamCount])
{
	const double dz_p_a1 = dz + a1;
	const double dz_m_a1 = dz - a1;
	const double *xu2 = ap.xu2.data();
	const double *yu2 = ap.yu2.data();
	const double *xy2 = ap.two_xuyu.data();
	const double *u4  = ap.u4.data();
	const double *goff = hasAberr ? ap.gamma_off.data() : nullptr;

	if (hasAberr)
	{
		if (bfZero)
			evalCompactRange<true, true>(k_start, k_end, xu2, yu2, xy2, u4, goff, p2_arr, op_arr,
				ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, e_out,
				g_out[0], g_out[1], g_out[2], g_out[3], g_out[4], g_out[5], g_out[6]);
		else
			evalCompactRange<true, false>(k_start, k_end, xu2, yu2, xy2, u4, goff, p2_arr, op_arr,
				ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, e_out,
				g_out[0], g_out[1], g_out[2], g_out[3], g_out[4], g_out[5], g_out[6]);
	}
	else
	{
		if (bfZero)
			evalCompactRange<false, true>(k_start, k_end, xu2, yu2, xy2, u4, goff, p2_arr, op_arr,
				ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, e_out,
				g_out[0], g_out[1], g_out[2], g_out[3], g_out[4], g_out[5], g_out[6]);
		else
			evalCompactRange<false, false>(k_start, k_end, xu2, yu2, xy2, u4, goff, p2_arr, op_arr,
				ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, e_out,
				g_out[0], g_out[1], g_out[2], g_out[3], g_out[4], g_out[5], g_out[6]);
	}
}

} // anonymous namespace

std::vector<ModularCtfOptimisation::ActivePixelsByGroup>
ModularCtfOptimisation::buildActivePixels(
	ObservationModel* obsModel,
	const std::vector<Image<RFLOAT>>& frqWghByGroup)
{
	const int ogc = obsModel->numberOfOpticsGroups();
	std::vector<ActivePixelsByGroup> out(ogc);
	const std::vector<double> angpix = obsModel->getPixelSizes();

	for (int og = 0; og < ogc; og++)
	{
		ActivePixelsByGroup &ap = out[og];
		const int s = obsModel->getBoxSize(og);
		const int sh = s / 2 + 1;
		ap.box_size = s;
		ap.sh = sh;
		ap.has_even_zernike = obsModel->hasEvenZernike;

		const double as = static_cast<double>(s) * angpix[og];
		const bool hasMag = obsModel->hasMagMatrices;
		double m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
		if (hasMag)
		{
			const Matrix2D<RFLOAT>& M = obsModel->getMagMatrix(og);
			m00 = M(0, 0); m01 = M(0, 1);
			m10 = M(1, 0); m11 = M(1, 1);
		}

		const BufferedImage<RFLOAT>* aberr = nullptr;
		if (ap.has_even_zernike)
		{
			aberr = &obsModel->getGammaOffset(og, s);
		}

		const Image<RFLOAT>& fwImg = frqWghByGroup[og];

		// Count active pixels first for tight single reservation
		size_t n_act = 0;
		for (int yi = 0; yi < s; yi++)
		for (int xi = 0; xi < sh; xi++)
		{
			if (fwImg(yi, xi) != 0.0) n_act++;
		}

		ap.pix_idx.reserve(n_act);
		ap.w_freq.reserve(n_act);
		ap.f_freq.reserve(n_act);
		ap.xu2.reserve(n_act);
		ap.yu2.reserve(n_act);
		ap.two_xuyu.reserve(n_act);
		ap.u4.reserve(n_act);
		if (ap.has_even_zernike) ap.gamma_off.reserve(n_act);

		double w_eff_acc = 0.0;
		double w_eff2_acc = 0.0;

		for (int yi = 0; yi < s; yi++)
		{
			// Preserve exact Nyquist convention: y <= s/2
			const double yy = (yi <= s / 2) ? (yi / as) : ((yi - s) / as);
			for (int xi = 0; xi < sh; xi++)
			{
				// Preserve exact frqWghByGroup[og](yi, xi) vs aberrationByGroup[og](xi, yi) indexing
				const double freqWgh = fwImg(yi, xi);
				if (freqWgh == 0.0) continue;

				const double wght = (xi == 0) ? 1.0 : 2.0;
				const double w = freqWgh * wght;
				const double xx = xi / as;
				const double xu = hasMag ? (m00 * xx + m01 * yy) : xx;
				const double yu = hasMag ? (m10 * xx + m11 * yy) : yy;

				const double x2 = xu * xu;
				const double y2 = yu * yu;
				const double u2 = x2 + y2;

				ap.pix_idx.push_back(yi * sh + xi);
				ap.w_freq.push_back(w);
				ap.f_freq.push_back(freqWgh);
				w_eff_acc += w;
				w_eff2_acc += w * freqWgh;
				ap.xu2.push_back(x2);
				ap.yu2.push_back(y2);
				ap.two_xuyu.push_back(2.0 * xu * yu);
				ap.u4.push_back(u2 * u2);
				if (ap.has_even_zernike)
				{
					ap.gamma_off.push_back((*aberr)(xi, yi));
				}
			}
		}

		ap.w_eff = w_eff_acc;
		ap.w_eff2 = w_eff2_acc;
	}

	return out;
}

void ModularCtfOptimisation::initCommon(std::string modeStr)
{
	if (num_treads < 1) num_treads = 1;

	initialValues.resize(CtfParamCount * particle_count);
	partK1.resize(particle_count);

	for (int p = 0; p < particle_count; p++)
	{
		CTF ctf;
		ctf.readByGroup(mdt, obsModel, p);

		std::vector<double> K = ctf.getK();
		partK1[p] = K[1];

		const double Axx = K[1] * ctf.getAxx();
		const double Axy = K[1] * ctf.getAxy();
		const double Ayy = K[1] * ctf.getAyy();

		const double avgDz = (Axx + Ayy) / 2.0;
		const double bfac = ctf.Bfac;
		const double kfac = ctf.scale;

		initialValues[CtfParamCount * p + Phase]               = -K[5] - K[3];
		initialValues[CtfParamCount * p + Defocus]             = avgDz;
		initialValues[CtfParamCount * p + Astigmatism1]        = Axx - avgDz;
		initialValues[CtfParamCount * p + Astigmatism2]        = Axy;
		initialValues[CtfParamCount * p + SphericalAberration] = K[2];
		initialValues[CtfParamCount * p + BFactor]             = bfac;
		initialValues[CtfParamCount * p + ScaleFactor]         = kfac;
	}

	modes = decodeModes(modeStr);
	has_per_micrograph_param = false;
	active_param_mask = 0u;

	int currOff = 0;
	for (int i = 0; i < CtfParamCount; i++)
	{
		switch (modes[i])
		{
			case PerParticle:
				paramOffset[i] = currOff;
				paramParticleStep[i] = 1;
				currOff += particle_count;
				active_param_mask |= (1u << i);
				break;

			case PerMicrograph:
				paramOffset[i] = currOff;
				paramParticleStep[i] = 0;
				currOff += 1;
				has_per_micrograph_param = true;
				active_param_mask |= (1u << i);
				break;

			case Fixed:
				paramOffset[i] = 0;
				paramParticleStep[i] = 0;
				break;
		}
	}

	param_count = currOff;
	angpix = obsModel->getPixelSizes();
}

void ModularCtfOptimisation::initSchedulesAndScratch()
{
	totalO2Sum = 0.0;
	for (int p = 0; p < particle_count; p++)
	{
		totalO2Sum += partO2Sum[p];
	}

	use_sparse_tiles = (gpuCtx == nullptr && num_treads > 1 && particle_count > 0 && particle_count < 2 * num_treads);

	if (gpuCtx != nullptr)
	{
		scratchGpuParams.resize(static_cast<size_t>(particle_count) * 8);
		scratchGpuOut.resize(static_cast<size_t>(particle_count) * 8);
		// Also size CPU fallback buffers so an unexpected GPU eval failure falls back safely
		scratchCost.resize(particle_count);
		if (has_per_micrograph_param)
		{
			scratchMgGrad.resize(static_cast<size_t>(particle_count) * CtfParamCount);
		}
	}
	else if (use_sparse_tiles)
	{
		workTiles.clear();
		for (int p = 0; p < particle_count; p++)
		{
			const int og = partOg[p];
			const int n_act = static_cast<int>((*activeByGroup)[og].pix_idx.size());
			for (int k0 = 0; k0 < n_act; k0 += kSparseBlockSize)
			{
				const int k1 = std::min(k0 + kSparseBlockSize, n_act);
				workTiles.push_back(WorkTile{p, k0, k1});
			}
		}
		scratchTileRes.resize(workTiles.size());
	}
	else
	{
		scratchCost.resize(particle_count);
		if (has_per_micrograph_param)
		{
			scratchMgGrad.resize(static_cast<size_t>(particle_count) * CtfParamCount);
		}
	}
}

ModularCtfOptimisation::ModularCtfOptimisation(
	MetaDataTable &mdt,
	ObservationModel* obsModel,
	const std::vector<Image<Complex>>& obs,
	const std::vector<Image<Complex>>& pred,
	const std::vector<Image<RFLOAT>>& frqWghByGroup,
	std::string modeStr,
	int num_treads,
	const std::vector<ActivePixelsByGroup>* precomputedActive)
	:
	mdt(mdt),
	obsModel(obsModel),
	particle_count(mdt.numberOfObjects()),
	param_count(0),
	num_treads(num_treads),
	has_per_micrograph_param(false),
	use_sparse_tiles(false),
	active_param_mask(0u),
	gv_self_checks(0),
	activeByGroup(precomputedActive),
	totalO2Sum(0.0),
	hasDefocusPrior(false),
	gpuCtx(nullptr)
{
	initCommon(modeStr);

	if (activeByGroup == nullptr)
	{
		ownedActiveByGroup = buildActivePixels(obsModel, frqWghByGroup);
		activeByGroup = &ownedActiveByGroup;
	}

	partOg.resize(particle_count);
	partOffsets.resize(particle_count);
	partO2Sum.assign(particle_count, 0.0);

	size_t total_act = 0;
	for (int p = 0; p < particle_count; p++)
	{
		const int og = obsModel->getOpticsGroup(mdt, p);
		partOg[p] = og;
		partOffsets[p] = total_act;
		total_act += (*activeByGroup)[og].pix_idx.size();
	}

	compactP2.resize(total_act);
	compactOP.resize(total_act);

	#pragma omp parallel for schedule(static) num_threads(this->num_treads)
	for (int p = 0; p < particle_count; p++)
	{
		const int og = partOg[p];
		const ActivePixelsByGroup &ap = (*activeByGroup)[og];
		const int n_act = static_cast<int>(ap.pix_idx.size());
		const int *pix_idx = ap.pix_idx.data();
		const double *w_freq = ap.w_freq.data();
		const Complex *obs_ptr = MULTIDIM_ARRAY(obs[p].data);
		const Complex *prd_ptr = MULTIDIM_ARRAY(pred[p].data);
		double *p2_dst = compactP2.data() + partOffsets[p];
		double *op_dst = compactOP.data() + partOffsets[p];

		double o2_acc = 0.0;
		for (int k = 0; k < n_act; k++)
		{
			const int idx = pix_idx[k];
			const double w = w_freq[k];
			const Complex zo = obs_ptr[idx];
			const Complex zp = prd_ptr[idx];
			p2_dst[k] = w * (zp.real * zp.real + zp.imag * zp.imag);
			op_dst[k] = w * (zo.real * zp.real + zo.imag * zp.imag);
			o2_acc   += w * (zo.real * zo.real + zo.imag * zo.imag);
		}
		partO2Sum[p] = o2_acc;
	}

	initSchedulesAndScratch();
}

ModularCtfOptimisation::ModularCtfOptimisation(
	MetaDataTable& mdt,
	ObservationModel* obsModel,
	const std::vector<ActivePixelsByGroup>& precomputedActive,
	const std::vector<int>& partOgIn,
	const std::vector<size_t>& partOffsetsIn,
	std::vector<double>&& compactP2In,
	std::vector<double>&& compactOPIn,
	std::vector<double>&& partO2SumIn,
	std::string modeStr,
	int num_treads,
	CudaCtfRefineContext* gpuCtxIn)
	:
	mdt(mdt),
	obsModel(obsModel),
	particle_count(mdt.numberOfObjects()),
	param_count(0),
	num_treads(num_treads),
	has_per_micrograph_param(false),
	use_sparse_tiles(false),
	active_param_mask(0u),
	gv_self_checks(0),
	activeByGroup(&precomputedActive),
	partOg(partOgIn),
	partOffsets(partOffsetsIn),
	compactP2(std::move(compactP2In)),
	compactOP(std::move(compactOPIn)),
	partO2Sum(std::move(partO2SumIn)),
	totalO2Sum(0.0),
	hasDefocusPrior(false),
	gpuCtx(gpuCtxIn)
{
	initCommon(modeStr);
	initSchedulesAndScratch();
}

double ModularCtfOptimisation::gradAndValue(
		const std::vector<double> &x,
		std::vector<double> &gradDest) const
{
	if (static_cast<int>(gradDest.size()) != param_count)
	{
		gradDest.resize(param_count);
	}
	if (particle_count == 0)
	{
		std::fill(gradDest.begin(), gradDest.end(), 0.0);
		return 0.0;
	}

	double total_cost = 0.0;
	bool evaluated = false;

#ifdef _CUDA_ENABLED
	if (gpuCtx != nullptr)
	{
		double *params_buf = scratchGpuParams.data();
		double *out_buf = scratchGpuOut.data();
		if (getCtfGpuOptMode() >= 1)
		{
			double *pin_p = nullptr, *pin_o = nullptr;
			if (cudaCtfRefineGetLbfgsPinnedBuffers(gpuCtx, &pin_p, &pin_o))
			{
				params_buf = pin_p;
				out_buf = pin_o;
			}
		}

		for (int p = 0; p < particle_count; p++)
		{
			double *dst = params_buf + static_cast<size_t>(p) * CtfParamCount;
			dst[Phase]               = readParam(Phase, x, p);
			dst[Defocus]             = readParam(Defocus, x, p);
			dst[Astigmatism1]        = readParam(Astigmatism1, x, p);
			dst[Astigmatism2]        = readParam(Astigmatism2, x, p);
			dst[SphericalAberration] = readParam(SphericalAberration, x, p);
			dst[BFactor]             = readParam(BFactor, x, p);
			dst[ScaleFactor]         = readParam(ScaleFactor, x, p);
		}

		if (cudaCtfRefineEvalDefocusGradAndValue(
				gpuCtx, particle_count, params_buf, out_buf, active_param_mask))
		{
			for (int cp = 0; cp < CtfParamCount; cp++)
			{
				if (modes[cp] == PerMicrograph)
					gradDest[paramOffset[cp]] = 0.0;
			}

			double gpu_cost = 0.0;
			for (int p = 0; p < particle_count; p++)
			{
				const double *row = out_buf + static_cast<size_t>(p) * 8;
				gpu_cost += row[0];
				for (int cp = 0; cp < CtfParamCount; cp++)
				{
					if (modes[cp] == PerParticle)
						gradDest[paramOffset[cp] + p] = row[1 + cp];
					else if (modes[cp] == PerMicrograph)
						gradDest[paramOffset[cp]] += row[1 + cp];
				}
			}
			total_cost = gpu_cost;
			evaluated = true;

			if (getCtfRegFastMode() == 2 && !compactP2.empty())
			{
				// Check first 2 evals of Stage 1 and first 2 evals of Stage 3 per micrograph
				if (gv_self_checks < 2 || (hasDefocusPrior && gv_self_checks < 4))
				{
					gv_self_checks++;
					double cpu_cost = 0.0;
					std::vector<double> cpu_grad(param_count, 0.0);
					for (int p = 0; p < particle_count; p++)
					{
						const int og = partOg[p];
						const ActivePixelsByGroup &ap = (*activeByGroup)[og];
						const int n_act = static_cast<int>(ap.pix_idx.size());
						double e_loc = 0.0;
						double g_loc[CtfParamCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
						dispatchCompactRange(
							ap.has_even_zernike, (readParam(BFactor, x, p) == 0.0),
							0, n_act, ap, compactP2.data() + partOffsets[p], compactOP.data() + partOffsets[p],
							readParam(Phase, x, p), readParam(Defocus, x, p), readParam(Astigmatism1, x, p),
							readParam(Astigmatism2, x, p), readParam(SphericalAberration, x, p),
							readParam(BFactor, x, p), readParam(ScaleFactor, x, p), e_loc, g_loc);
						cpu_cost += e_loc + partO2Sum[p];
						for (int cp = 0; cp < CtfParamCount; cp++)
						{
							if (modes[cp] == PerParticle)
								cpu_grad[paramOffset[cp] + p] = g_loc[cp];
							else if (modes[cp] == PerMicrograph)
								cpu_grad[paramOffset[cp]] += g_loc[cp];
						}
					}
					const double cost_abs = std::fabs(total_cost - cpu_cost);
					const double cost_scale = std::max(1e-30, std::fabs(cpu_cost));
					const double cost_rel = cost_abs / cost_scale;
					double max_gdiff = 0.0, max_gref = 0.0;
					for (int i = 0; i < param_count; i++)
					{
						max_gref = std::max(max_gref, std::fabs(cpu_grad[i]));
						max_gdiff = std::max(max_gdiff, std::fabs(gradDest[i] - cpu_grad[i]));
					}
					const double grad_rel = max_gdiff / std::max(1e-30, max_gref);
					const bool cost_ok = std::isfinite(cost_abs) && (cost_abs <= 1e-15 + 1e-9 * std::fabs(cpu_cost));
					const bool grad_ok = std::isfinite(max_gdiff) && (max_gdiff <= 1e-15 + 1e-9 * max_gref);
					if (!cost_ok || !grad_ok)
					{
						REPORT_ERROR("RELION_CTF_REG_FAST=2 self-check FAILED in gradAndValue: cost_rel="
							+ std::to_string(cost_rel) + " grad_rel=" + std::to_string(grad_rel));
					}
					static std::atomic<int> gv_logs(0);
					if (gv_logs.fetch_add(1, std::memory_order_relaxed) < 4)
					{
						std::cout << " [RELION_CTF_REG_FAST=2] PASS gradAndValue (pc=" << particle_count
						          << ", prior=" << (hasDefocusPrior ? 1 : 0)
						          << ", cost_rel=" << cost_rel << ", grad_rel=" << grad_rel << ")" << std::endl;
					}
				}
			}
		}
		else if (compactP2.empty())
		{
			// Lazily download raw compact arrays from GPU on unexpected GPU eval failure
			size_t total_act = 0;
			for (int p = 0; p < particle_count; p++)
				total_act += (*activeByGroup)[partOg[p]].pix_idx.size();
			if (total_act > 0)
			{
				auto *self = const_cast<ModularCtfOptimisation *>(this);
				self->compactP2.resize(total_act);
				self->compactOP.resize(total_act);
				if (static_cast<int>(self->partO2Sum.size()) != particle_count)
					self->partO2Sum.assign(particle_count, 0.0);
				if (!cudaCtfRefineDownloadLbfgsCompact(
						gpuCtx, particle_count, partOg.data(), partOffsets.data(), total_act,
						self->compactP2.data(), self->compactOP.data(), self->partO2Sum.data()))
				{
					self->compactP2.clear();
					self->compactOP.clear();
					REPORT_ERROR("ModularCtfOptimisation::gradAndValue: GPU L-BFGS evaluation failed.");
				}
				double o2tot = 0.0;
				for (int p = 0; p < particle_count; p++) o2tot += self->partO2Sum[p];
				self->totalO2Sum = o2tot;
			}
		}
	}
#endif

	if (!evaluated)
	{
		if (use_sparse_tiles)
		{
			const int ntiles = static_cast<int>(workTiles.size());
			double tile_cost = totalO2Sum;

			#pragma omp parallel num_threads(num_treads)
			{
				#pragma omp for schedule(static)
				for (int tidx = 0; tidx < ntiles; tidx++)
				{
					const WorkTile &wt = workTiles[tidx];
					const int p = wt.p;
					const int og = partOg[p];
					const ActivePixelsByGroup &ap = (*activeByGroup)[og];

					const double ph = readParam(Phase, x, p);
					const double dz = readParam(Defocus, x, p);
					const double a1 = readParam(Astigmatism1, x, p);
					const double a2 = readParam(Astigmatism2, x, p);
					const double cs = readParam(SphericalAberration, x, p);
					const double bf = readParam(BFactor, x, p);
					const double kf = readParam(ScaleFactor, x, p);

					const double *p2_arr = compactP2.data() + partOffsets[p];
					const double *op_arr = compactOP.data() + partOffsets[p];

					TileResult &tr = scratchTileRes[tidx];
					dispatchCompactRange(
						ap.has_even_zernike, (bf == 0.0),
						wt.k_start, wt.k_end, ap, p2_arr, op_arr,
						ph, dz, a1, a2, cs, bf, kf, tr.e, tr.g);
				}

				// Deterministic serial reduction in exact ascending (p, block) order
				#pragma omp single
				{
					std::fill(gradDest.begin(), gradDest.end(), 0.0);
					for (int tidx = 0; tidx < ntiles; tidx++)
					{
						const int p = workTiles[tidx].p;
						const TileResult &tr = scratchTileRes[tidx];
						tile_cost += tr.e;
						for (int cp = 0; cp < CtfParamCount; cp++)
						{
							if (modes[cp] != Fixed)
							{
								gradDest[paramOffset[cp] + p * paramParticleStep[cp]] += tr.g[cp];
							}
						}
					}
				}
			}

			total_cost = tile_cost;
		}
		else
		{
			#pragma omp parallel num_threads(num_treads)
			{
				#pragma omp for schedule(static)
				for (int p = 0; p < particle_count; p++)
				{
					const int og = partOg[p];
					const ActivePixelsByGroup &ap = (*activeByGroup)[og];
					const int n_act = static_cast<int>(ap.pix_idx.size());

					const double ph = readParam(Phase, x, p);
					const double dz = readParam(Defocus, x, p);
					const double a1 = readParam(Astigmatism1, x, p);
					const double a2 = readParam(Astigmatism2, x, p);
					const double cs = readParam(SphericalAberration, x, p);
					const double bf = readParam(BFactor, x, p);
					const double kf = readParam(ScaleFactor, x, p);

					const double *p2_arr = compactP2.data() + partOffsets[p];
					const double *op_arr = compactOP.data() + partOffsets[p];

					double e_loc = 0.0;
					double g_loc[CtfParamCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

					dispatchCompactRange(
						ap.has_even_zernike, (bf == 0.0),
						0, n_act, ap, p2_arr, op_arr,
						ph, dz, a1, a2, cs, bf, kf, e_loc, g_loc);

					scratchCost[p] = e_loc + partO2Sum[p];

					for (int cp = 0; cp < CtfParamCount; cp++)
					{
						if (modes[cp] == PerParticle)
						{
							gradDest[paramOffset[cp] + p] = g_loc[cp];
						}
					}

					if (has_per_micrograph_param)
					{
						double *mg_row = scratchMgGrad.data() + static_cast<size_t>(p) * CtfParamCount;
						for (int cp = 0; cp < CtfParamCount; cp++)
						{
							mg_row[cp] = g_loc[cp];
						}
					}
				}

				// Deterministic reduction in exact ascending particle order
				#pragma omp single
				{
					double cost_acc = 0.0;
					for (int p = 0; p < particle_count; p++)
					{
						cost_acc += scratchCost[p];
					}
					total_cost = cost_acc;

					if (has_per_micrograph_param)
					{
						for (int cp = 0; cp < CtfParamCount; cp++)
						{
							if (modes[cp] == PerMicrograph)
							{
								double g_acc = 0.0;
								for (int p = 0; p < particle_count; p++)
								{
									g_acc += scratchMgGrad[static_cast<size_t>(p) * CtfParamCount + cp];
								}
								gradDest[paramOffset[cp]] = g_acc;
							}
						}
					}
				}
			}
		}
	}

	if (hasDefocusPrior && modes[Defocus] == PerParticle)
	{
		addDefocusPrior(x, total_cost, gradDest);
	}

	return total_cost;
}

void ModularCtfOptimisation::setDefocusPrior(
	const std::vector<double>& dzPlane,
	const std::vector<double>& alpha)
{
	if (static_cast<int>(dzPlane.size()) != particle_count ||
	    static_cast<int>(alpha.size()) != particle_count)
	{
		REPORT_ERROR("ModularCtfOptimisation::setDefocusPrior: vector size mismatch with particle_count.");
	}
	priorDzPlane = dzPlane;
	priorAlpha = alpha;
	hasDefocusPrior = true;
}

void ModularCtfOptimisation::clearDefocusPrior()
{
	hasDefocusPrior = false;
	priorDzPlane.clear();
	priorAlpha.clear();
}

void ModularCtfOptimisation::addDefocusPrior(
	const std::vector<double>& x,
	double& total_cost,
	std::vector<double>& gradDest) const
{
	const int dzOff = paramOffset[Defocus];
	for (int p = 0; p < particle_count; p++)
	{
		const double alpha = priorAlpha[p];
		if (alpha <= 0.0) continue;
		const int idx = dzOff + p;
		const double diff = x[idx] - priorDzPlane[p];
		total_cost += 0.5 * alpha * diff * diff;
		gradDest[idx] += alpha * diff;
	}
}

namespace
{

template <bool HasAberr, bool BfZero>
inline void evalDiagParticleCpu(
	int n_act,
	const double * __restrict__ xu2,
	const double * __restrict__ yu2,
	const double * __restrict__ xy2,
	const double * __restrict__ u4,
	const double * __restrict__ goff,
	const double * __restrict__ f_freq,
	const double * __restrict__ p2_arr,
	const double * __restrict__ op_arr,
	double ph, double dz_p_a1, double a2, double dz_m_a1, double cs, double bf, double kf, double K1,
	double &e_sum_out, double &h_sum_out, double &v_sum_out)
{
	const double neg_bf_4 = -0.25 * bf;
	double e_sum = 0.0, h_sum = 0.0, v_sum = 0.0;
	for (int k = 0; k < n_act; k++)
	{
		const double x2  = xu2[k];
		const double y2  = yu2[k];
		const double xy2k = xy2[k];
		const double u4k = u4[k];
		const double u2  = x2 + y2;

		double gamma = ph + dz_p_a1 * x2 + a2 * xy2k + dz_m_a1 * y2 + cs * u4k;
		if constexpr (HasAberr)
			gamma += goff[k];

		double sg, cg;
		SINCOS(gamma, &sg, &cg);

		const double env = BfZero ? 1.0 : exp(neg_bf_4 * u2);
		const double kf_env = kf * env;
		const double ctfVal = kf_env * (-sg);

		const double p2 = p2_arr[k];
		const double op = op_arr[k];

		e_sum += ctfVal * (ctfVal * p2 - 2.0 * op);

		const double c_prime = K1 * u2 * kf_env * cg;
		const double cp2_p2 = (c_prime * c_prime) * p2;
		h_sum += cp2_p2;
		v_sum += f_freq[k] * cp2_p2;
	}
	e_sum_out = e_sum;
	h_sum_out = h_sum;
	v_sum_out = v_sum;
}

template <bool HasAberr, bool BfZero>
inline double eval1DCostParticleCpu(
	int n_act,
	const double * __restrict__ xu2,
	const double * __restrict__ yu2,
	const double * __restrict__ xy2,
	const double * __restrict__ u4,
	const double * __restrict__ goff,
	const double * __restrict__ p2_arr,
	const double * __restrict__ op_arr,
	double ph, double dz_p_a1, double a2, double dz_m_a1, double cs, double bf, double kf)
{
	const double neg_bf_4 = -0.25 * bf;
	double e_sum = 0.0;
	for (int k = 0; k < n_act; k++)
	{
		const double x2  = xu2[k];
		const double y2  = yu2[k];
		const double xy2k = xy2[k];
		const double u4k = u4[k];
		const double u2  = x2 + y2;

		double gamma = ph + dz_p_a1 * x2 + a2 * xy2k + dz_m_a1 * y2 + cs * u4k;
		if constexpr (HasAberr)
			gamma += goff[k];

		const double sg = std::sin(gamma);
		const double env = BfZero ? 1.0 : exp(neg_bf_4 * u2);
		const double ctfVal = kf * env * (-sg);

		e_sum += ctfVal * (ctfVal * p2_arr[k] - 2.0 * op_arr[k]);
	}
	return e_sum;
}

} // anonymous namespace

void ModularCtfOptimisation::computeStage1DefocusDiagnostics(
	const std::vector<double>& x,
	std::vector<double>& out_E,
	std::vector<double>& out_H,
	std::vector<double>& out_V,
	std::vector<double>& out_K1,
	std::vector<double>& out_Weff,
	std::vector<double>& out_Weff2) const
{
	out_E.assign(particle_count, 0.0);
	out_H.assign(particle_count, 0.0);
	out_V.assign(particle_count, 0.0);
	out_K1.assign(particle_count, 0.0);
	out_Weff.assign(particle_count, 0.0);
	out_Weff2.assign(particle_count, 0.0);

	if (particle_count == 0) return;

	const int fast_mode = getCtfRegFastMode();
	bool gpu_done = false;

#ifdef _CUDA_ENABLED
	if (fast_mode >= 1 && gpuCtx != nullptr)
	{
		double *params_buf = scratchGpuParams.data();
		double *out_buf = scratchGpuOut.data();
		if (getCtfGpuOptMode() >= 1)
		{
			double *pin_p = nullptr, *pin_o = nullptr;
			if (cudaCtfRefineGetLbfgsPinnedBuffers(gpuCtx, &pin_p, &pin_o))
			{
				params_buf = pin_p;
				out_buf = pin_o;
			}
		}

		for (int p = 0; p < particle_count; p++)
		{
			double *dst = params_buf + static_cast<size_t>(p) * 8;
			dst[0] = readParam(Phase, x, p);
			dst[1] = readParam(Defocus, x, p);
			dst[2] = readParam(Astigmatism1, x, p);
			dst[3] = readParam(Astigmatism2, x, p);
			dst[4] = readParam(SphericalAberration, x, p);
			dst[5] = readParam(BFactor, x, p);
			dst[6] = readParam(ScaleFactor, x, p);
			dst[7] = partK1[p];
		}
		if (cudaCtfRefineEvalDefocusDiagnostics(
				gpuCtx, particle_count, params_buf, out_buf))
		{
			for (int p = 0; p < particle_count; p++)
			{
				const ActivePixelsByGroup &ap = (*activeByGroup)[partOg[p]];
				const double *row = out_buf + static_cast<size_t>(p) * 3;
				out_E[p]     = row[0];
				out_H[p]     = row[1];
				out_V[p]     = row[2];
				out_K1[p]    = partK1[p];
				out_Weff[p]  = ap.w_eff;
				out_Weff2[p] = ap.w_eff2;
			}
			gpu_done = true;
		}
	}
#endif

	if (!gpu_done && compactP2.empty())
	{
#ifdef _CUDA_ENABLED
		if (gpuCtx != nullptr)
		{
			size_t total_act = 0;
			for (int p = 0; p < particle_count; p++)
				total_act += (*activeByGroup)[partOg[p]].pix_idx.size();
			if (total_act > 0)
			{
				auto *self = const_cast<ModularCtfOptimisation *>(this);
				self->compactP2.resize(total_act);
				self->compactOP.resize(total_act);
				if (static_cast<int>(self->partO2Sum.size()) != particle_count)
					self->partO2Sum.assign(particle_count, 0.0);
				if (!cudaCtfRefineDownloadLbfgsCompact(
						gpuCtx, particle_count, partOg.data(), partOffsets.data(), total_act,
						self->compactP2.data(), self->compactOP.data(), self->partO2Sum.data()))
				{
					self->compactP2.clear();
					self->compactOP.clear();
				}
				else
				{
					double o2tot = 0.0;
					for (int p = 0; p < particle_count; p++) o2tot += self->partO2Sum[p];
					self->totalO2Sum = o2tot;
				}
			}
		}
#endif
		if (compactP2.empty())
		{
			for (int p = 0; p < particle_count; p++)
			{
				if (!(*activeByGroup)[partOg[p]].pix_idx.empty())
					REPORT_ERROR("ModularCtfOptimisation::computeStage1DefocusDiagnostics: GPU evaluation failed and host compact arrays are empty.");
			}
		}
	}

	if (!gpu_done || (fast_mode == 2 && !compactP2.empty()))
	{
		std::vector<double> ref_E, ref_H, ref_V;
		double *dst_E = gpu_done ? (ref_E.assign(particle_count, 0.0), ref_E.data()) : out_E.data();
		double *dst_H = gpu_done ? (ref_H.assign(particle_count, 0.0), ref_H.data()) : out_H.data();
		double *dst_V = gpu_done ? (ref_V.assign(particle_count, 0.0), ref_V.data()) : out_V.data();

		#pragma omp parallel for schedule(static) num_threads(num_treads)
		for (int p = 0; p < particle_count; p++)
		{
			const int og = partOg[p];
			const ActivePixelsByGroup &ap = (*activeByGroup)[og];
			const int n_act = static_cast<int>(ap.pix_idx.size());

			const double ph = readParam(Phase, x, p);
			const double dz = readParam(Defocus, x, p);
			const double a1 = readParam(Astigmatism1, x, p);
			const double a2 = readParam(Astigmatism2, x, p);
			const double cs = readParam(SphericalAberration, x, p);
			const double bf = readParam(BFactor, x, p);
			const double kf = readParam(ScaleFactor, x, p);
			const double K1 = partK1[p];

			const double dz_p_a1 = dz + a1;
			const double dz_m_a1 = dz - a1;
			const bool bfZero = (bf == 0.0);
			const bool hasAberr = ap.has_even_zernike;

			const double *xu2 = ap.xu2.data();
			const double *yu2 = ap.yu2.data();
			const double *xy2 = ap.two_xuyu.data();
			const double *u4  = ap.u4.data();
			const double *goff = hasAberr ? ap.gamma_off.data() : nullptr;
			const double *f_freq = ap.f_freq.data();
			const double *p2_arr = (n_act > 0) ? (compactP2.data() + partOffsets[p]) : nullptr;
			const double *op_arr = (n_act > 0) ? (compactOP.data() + partOffsets[p]) : nullptr;

			double e_sum = 0.0, h_sum = 0.0, v_sum = 0.0;
			if (hasAberr)
			{
				if (bfZero)
					evalDiagParticleCpu<true, true>(n_act, xu2, yu2, xy2, u4, goff, f_freq, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, K1, e_sum, h_sum, v_sum);
				else
					evalDiagParticleCpu<true, false>(n_act, xu2, yu2, xy2, u4, goff, f_freq, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, K1, e_sum, h_sum, v_sum);
			}
			else
			{
				if (bfZero)
					evalDiagParticleCpu<false, true>(n_act, xu2, yu2, xy2, u4, goff, f_freq, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, K1, e_sum, h_sum, v_sum);
				else
					evalDiagParticleCpu<false, false>(n_act, xu2, yu2, xy2, u4, goff, f_freq, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf, K1, e_sum, h_sum, v_sum);
			}

			dst_E[p]     = e_sum + partO2Sum[p];
			dst_H[p]     = 2.0 * h_sum;
			dst_V[p]     = 2.0 * v_sum;
			if (!gpu_done)
			{
				out_K1[p]    = K1;
				out_Weff[p]  = ap.w_eff;
				out_Weff2[p] = ap.w_eff2;
			}
		}

		if (gpu_done && fast_mode == 2)
		{
			double max_rel = 0.0;
			for (int p = 0; p < particle_count; p++)
			{
				const double aE = std::fabs(out_E[p] - ref_E[p]);
				const double aH = std::fabs(out_H[p] - ref_H[p]);
				const double aV = std::fabs(out_V[p] - ref_V[p]);
				if (!std::isfinite(aE) || !std::isfinite(aH) || !std::isfinite(aV))
					REPORT_ERROR("RELION_CTF_REG_FAST=2 self-check FAILED: non-finite diagnostics");
				const double rE = aE / std::max(1e-30, std::fabs(ref_E[p]));
				const double rH = aH / std::max(1e-30, std::fabs(ref_H[p]));
				const double rV = aV / std::max(1e-30, std::fabs(ref_V[p]));
				const bool okE = (aE <= 1e-18 + 1e-10 * std::fabs(ref_E[p]));
				const bool okH = (aH <= 1e-18 + 1e-10 * std::fabs(ref_H[p]));
				const bool okV = (aV <= 1e-18 + 1e-10 * std::fabs(ref_V[p]));
				if (!okE || !okH || !okV)
				{
					REPORT_ERROR("RELION_CTF_REG_FAST=2 self-check FAILED in computeStage1DefocusDiagnostics: rE="
						+ std::to_string(rE) + " rH=" + std::to_string(rH) + " rV=" + std::to_string(rV));
				}
				max_rel = std::max(max_rel, std::max(rE, std::max(rH, rV)));
			}
			static std::atomic<int> diag_checks(0);
			if (diag_checks.fetch_add(1, std::memory_order_relaxed) < 4)
			{
				std::cout << " [RELION_CTF_REG_FAST=2] PASS Stage1DefocusDiagnostics (pc=" << particle_count
				          << ", max_rel=" << max_rel << ")" << std::endl;
			}
		}
	}
}

void ModularCtfOptimisation::evaluateParticles1DCost(
	const std::vector<double>& x,
	const std::vector<double>& dzCandidates,
	const std::vector<double>& activeAlpha,
	std::vector<double>& outCost) const
{
	outCost.assign(particle_count, 0.0);
	if (particle_count == 0) return;

	if (static_cast<int>(dzCandidates.size()) != particle_count ||
	    static_cast<int>(activeAlpha.size()) != particle_count)
	{
		REPORT_ERROR("ModularCtfOptimisation::evaluateParticles1DCost: vector size mismatch.");
	}

	const int fast_mode = getCtfRegFastMode();
	bool gpu_done = false;

#ifdef _CUDA_ENABLED
	if (fast_mode >= 1 && gpuCtx != nullptr)
	{
		double *params_buf = scratchGpuParams.data();
		double *out_buf = scratchGpuOut.data();
		if (getCtfGpuOptMode() >= 1)
		{
			double *pin_p = nullptr, *pin_o = nullptr;
			if (cudaCtfRefineGetLbfgsPinnedBuffers(gpuCtx, &pin_p, &pin_o))
			{
				params_buf = pin_p;
				out_buf = pin_o;
			}
		}

		for (int p = 0; p < particle_count; p++)
		{
			double *dst = params_buf + static_cast<size_t>(p) * CtfParamCount;
			dst[Phase]               = readParam(Phase, x, p);
			dst[Defocus]             = dzCandidates[p];
			dst[Astigmatism1]        = readParam(Astigmatism1, x, p);
			dst[Astigmatism2]        = readParam(Astigmatism2, x, p);
			dst[SphericalAberration] = readParam(SphericalAberration, x, p);
			dst[BFactor]             = readParam(BFactor, x, p);
			dst[ScaleFactor]         = readParam(ScaleFactor, x, p);
		}
		if (cudaCtfRefineEvalDefocus1DCost(
				gpuCtx, particle_count, params_buf, out_buf))
		{
			for (int p = 0; p < particle_count; p++)
			{
				if (activeAlpha[p] <= 0.0) continue;
				double cost = out_buf[p];
				if (hasDefocusPrior && p < static_cast<int>(priorAlpha.size()) && priorAlpha[p] > 0.0)
				{
					const double diff = dzCandidates[p] - priorDzPlane[p];
					cost += 0.5 * priorAlpha[p] * diff * diff;
				}
				outCost[p] = cost;
			}
			gpu_done = true;
		}
	}
#endif

	if (!gpu_done)
	{
		if (compactP2.empty())
		{
#ifdef _CUDA_ENABLED
			if (gpuCtx != nullptr)
			{
				size_t total_act = 0;
				for (int p = 0; p < particle_count; p++)
					total_act += (*activeByGroup)[partOg[p]].pix_idx.size();
				if (total_act > 0)
				{
					auto *self = const_cast<ModularCtfOptimisation *>(this);
					self->compactP2.resize(total_act);
					self->compactOP.resize(total_act);
					if (static_cast<int>(self->partO2Sum.size()) != particle_count)
						self->partO2Sum.assign(particle_count, 0.0);
					if (!cudaCtfRefineDownloadLbfgsCompact(
							gpuCtx, particle_count, partOg.data(), partOffsets.data(), total_act,
							self->compactP2.data(), self->compactOP.data(), self->partO2Sum.data()))
					{
						self->compactP2.clear();
						self->compactOP.clear();
					}
					else
					{
						double o2tot = 0.0;
						for (int p = 0; p < particle_count; p++) o2tot += self->partO2Sum[p];
						self->totalO2Sum = o2tot;
					}
				}
			}
#endif
			if (compactP2.empty())
			{
				for (int p = 0; p < particle_count; p++)
				{
					if (activeAlpha[p] > 0.0 && !(*activeByGroup)[partOg[p]].pix_idx.empty())
						REPORT_ERROR("ModularCtfOptimisation::evaluateParticles1DCost: GPU evaluation failed and host compact arrays are empty.");
				}
			}
		}
		#pragma omp parallel for schedule(static) num_threads(num_treads)
		for (int p = 0; p < particle_count; p++)
		{
			if (activeAlpha[p] <= 0.0) continue;
			const int og = partOg[p];
			const ActivePixelsByGroup &ap = (*activeByGroup)[og];
			const int n_act = static_cast<int>(ap.pix_idx.size());

			const double ph = readParam(Phase, x, p);
			const double a1 = readParam(Astigmatism1, x, p);
			const double a2 = readParam(Astigmatism2, x, p);
			const double cs = readParam(SphericalAberration, x, p);
			const double bf = readParam(BFactor, x, p);
			const double kf = readParam(ScaleFactor, x, p);

			const double dz_p_a1 = dzCandidates[p] + a1;
			const double dz_m_a1 = dzCandidates[p] - a1;
			const bool bfZero = (bf == 0.0);
			const bool hasAberr = ap.has_even_zernike;

			const double *xu2 = ap.xu2.data();
			const double *yu2 = ap.yu2.data();
			const double *xy2 = ap.two_xuyu.data();
			const double *u4  = ap.u4.data();
			const double *goff = hasAberr ? ap.gamma_off.data() : nullptr;
			const double *p2_arr = (n_act > 0) ? (compactP2.data() + partOffsets[p]) : nullptr;
			const double *op_arr = (n_act > 0) ? (compactOP.data() + partOffsets[p]) : nullptr;

			double e_sum = 0.0;
			if (hasAberr)
			{
				if (bfZero)
					e_sum = eval1DCostParticleCpu<true, true>(n_act, xu2, yu2, xy2, u4, goff, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf);
				else
					e_sum = eval1DCostParticleCpu<true, false>(n_act, xu2, yu2, xy2, u4, goff, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf);
			}
			else
			{
				if (bfZero)
					e_sum = eval1DCostParticleCpu<false, true>(n_act, xu2, yu2, xy2, u4, goff, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf);
				else
					e_sum = eval1DCostParticleCpu<false, false>(n_act, xu2, yu2, xy2, u4, goff, p2_arr, op_arr, ph, dz_p_a1, a2, dz_m_a1, cs, bf, kf);
			}

			double cost = e_sum + partO2Sum[p];
			if (hasDefocusPrior && p < static_cast<int>(priorAlpha.size()) && priorAlpha[p] > 0.0)
			{
				const double diff = dzCandidates[p] - priorDzPlane[p];
				cost += 0.5 * priorAlpha[p] * diff * diff;
			}
			outCost[p] = cost;
		}
	}

	if (fast_mode == 2 && !compactP2.empty())
	{
		double max_rel = 0.0;
		for (int p = 0; p < particle_count; p++)
		{
			if (activeAlpha[p] <= 0.0) continue;
			const double ref = evaluateParticle1DCost(p, x, dzCandidates[p]);
			const double ad = std::fabs(outCost[p] - ref);
			const double rel = ad / std::max(1e-30, std::fabs(ref));
			if (!std::isfinite(ad) || ad > 1e-18 + 1e-10 * std::fabs(ref))
			{
				REPORT_ERROR("RELION_CTF_REG_FAST=2 self-check FAILED in evaluateParticles1DCost: max_rel=" + std::to_string(rel));
			}
			if (rel > max_rel) max_rel = rel;
		}
		static std::atomic<int> cost1d_checks(0);
		if (cost1d_checks.fetch_add(1, std::memory_order_relaxed) < 4)
		{
			std::cout << " [RELION_CTF_REG_FAST=2] PASS evaluateParticles1DCost (pc=" << particle_count
			          << ", gpu=" << (gpu_done ? 1 : 0) << ", max_rel=" << max_rel << ")" << std::endl;
		}
	}
}

double ModularCtfOptimisation::evaluateParticle1DCost(
	int p, const std::vector<double>& x, double dz_candidate) const
{
	if (p < 0 || p >= particle_count)
	{
		REPORT_ERROR("ModularCtfOptimisation::evaluateParticle1DCost: particle index out of range.");
	}

	const int og = partOg[p];
	const ActivePixelsByGroup &ap = (*activeByGroup)[og];
	const int n_act = static_cast<int>(ap.pix_idx.size());

	const double ph = readParam(Phase, x, p);
	const double a1 = readParam(Astigmatism1, x, p);
	const double a2 = readParam(Astigmatism2, x, p);
	const double cs = readParam(SphericalAberration, x, p);
	const double bf = readParam(BFactor, x, p);
	const double kf = readParam(ScaleFactor, x, p);

	const double dz_p_a1 = dz_candidate + a1;
	const double dz_m_a1 = dz_candidate - a1;
	const double neg_bf_4 = -0.25 * bf;
	const bool bfZero = (bf == 0.0);
	const bool hasAberr = ap.has_even_zernike;

	const double *xu2 = ap.xu2.data();
	const double *yu2 = ap.yu2.data();
	const double *xy2 = ap.two_xuyu.data();
	const double *u4  = ap.u4.data();
	const double *goff = hasAberr ? ap.gamma_off.data() : nullptr;
	const double *p2_arr = (n_act > 0) ? (compactP2.data() + partOffsets[p]) : nullptr;
	const double *op_arr = (n_act > 0) ? (compactOP.data() + partOffsets[p]) : nullptr;

	double e_sum = 0.0;
	for (int k = 0; k < n_act; k++)
	{
		const double x2  = xu2[k];
		const double y2  = yu2[k];
		const double xy2k = xy2[k];
		const double u4k = u4[k];
		const double u2  = x2 + y2;

		double gamma = ph + dz_p_a1 * x2 + a2 * xy2k + dz_m_a1 * y2 + cs * u4k;
		if (hasAberr)
		{
			gamma += goff[k];
		}

		double sg, cg;
		SINCOS(gamma, &sg, &cg);

		const double env = bfZero ? 1.0 : exp(neg_bf_4 * u2);
		const double ctfVal = kf * env * (-sg);

		e_sum += ctfVal * (ctfVal * p2_arr[k] - 2.0 * op_arr[k]);
	}

	double cost = e_sum + partO2Sum[p];
	if (hasDefocusPrior && p < static_cast<int>(priorAlpha.size()) && priorAlpha[p] > 0.0)
	{
		const double diff = dz_candidate - priorDzPlane[p];
		cost += 0.5 * priorAlpha[p] * diff * diff;
	}
	return cost;
}

std::vector<double> ModularCtfOptimisation::encodeInitial()
{
	std::vector<double> out(param_count, 0.0);
	if (particle_count == 0) return out;
	
	for (int cp = 0; cp < CtfParamCount; cp++)
	{
		switch (modes[cp])
		{
			case PerParticle:
			{
				for (int p = 0; p < particle_count; p++)
				{
					out[paramOffset[cp] + p] = initialValues[CtfParamCount * p + cp];
				}
				
				break;
			}
				
			case PerMicrograph:
			{
				out[paramOffset[cp]] = initialValues[cp]; // returning value of first particle
				
				break;
			}
				
			case Fixed:
			{				
				break;
			}
		}
	}
	
	return out;
}

void ModularCtfOptimisation::writeToTable(const std::vector<double> &x)
{
	for (int p = 0; p < particle_count; p++)
	{
		const double ph = readParam(Phase, x, p);
		const double dz = readParam(Defocus, x, p);
		const double a1 = readParam(Astigmatism1, x, p);
		const double a2 = readParam(Astigmatism2, x, p);
		const double cs = readParam(SphericalAberration, x, p);
		const double bf = readParam(BFactor, x, p);
		const double kf = readParam(ScaleFactor, x, p);
				
		CTF ctf;
		ctf.readByGroup(mdt, obsModel, p);
		
		std::vector<double> K = ctf.getK();		
		
		d2Matrix A(-(dz+a1)/ K[1],  -a2 / K[1],
				       -a2 / K[1],  -(dz-a1) / K[1]);
		
		RFLOAT defocusU, defocusV, angleDeg;		
		MagnificationHelper::matrixToPolar(A, defocusU, defocusV, angleDeg);
		
		RFLOAT local_kV = ctf.kV * 1e3;		
		const double lambda = 12.2643247 / sqrt(local_kV * (1. + local_kV * 0.978466e-6));
		
		// ph = -K[5] - K[3] = -DEG2RAD(phase_shift) - atan(Q0/sqrt(1-Q0*Q0));
		// => phase_shift = RAD2DEG(-ph - K[3])
		if (modes[Phase] != Fixed)	
			mdt.setValue(EMDL_CTF_PHASESHIFT, RAD2DEG(-ph - K[3]), p);	
		
		mdt.setValue(EMDL_CTF_DEFOCUSU, defocusU, p);
		mdt.setValue(EMDL_CTF_DEFOCUSV, defocusV, p);
		mdt.setValue(EMDL_CTF_DEFOCUS_ANGLE, angleDeg, p);
		
		// cs = K[2] = (PI / 2) * C_s * 1e7 * lambda^3
		// => C_s = cs * (2/PI) / (1e7 / lambda^3)	
		if (modes[SphericalAberration] != Fixed)
			mdt.setValue(EMDL_CTF_CS, 2 * cs / (1e7 * PI * lambda*lambda*lambda), p);

		if (modes[BFactor] != Fixed)
			mdt.setValue(EMDL_CTF_BFACTOR, bf, p);

		if (modes[ScaleFactor] != Fixed)
			mdt.setValue(EMDL_CTF_SCALEFACTOR, kf, p);
	}
}

bool ModularCtfOptimisation::validateModeString(std::string mode)
{
	if (mode.length() != 5) return false;
	
	for (int i = 0; i < 5; i++)
	{
		if (mode[i] != 'p' && mode[i] != 'm' && mode[i] != 'f')
		{
			return false;
		}
	}
	
	return true;
}

std::vector<ModularCtfOptimisation::Mode> ModularCtfOptimisation::decodeModes(std::string s)
{
	std::vector<Mode> out(CtfParamCount);
	
	std::vector<Mode> charToMode(256, Fixed);
	
	charToMode[(unsigned char)'p'] = PerParticle;
	charToMode[(unsigned char)'m'] = PerMicrograph;
	
	out[Phase]                = charToMode[(unsigned char)s[0]];
	out[Defocus]              = charToMode[(unsigned char)s[1]];
	out[Astigmatism1]         = charToMode[(unsigned char)s[2]];
	out[Astigmatism2]         = charToMode[(unsigned char)s[2]];
	out[SphericalAberration]  = charToMode[(unsigned char)s[3]];
	out[BFactor]              = charToMode[(unsigned char)s[4]];
	out[ScaleFactor]          = charToMode[(unsigned char)s[4]];
	
	return out;
}

PlaneCtfOptimisation::PlaneCtfOptimisation(
	const ModularCtfOptimisation& baseOpt,
	const std::vector<double>& dX,
	const std::vector<double>& dY,
	bool fitSlope,
	double fixedA,
	double fixedB)
	:
	mco(baseOpt),
	particle_count(baseOpt.getParticleCount()),
	full_param_count(baseOpt.getParamCount()),
	dz_offset(baseOpt.getParamOffset(ModularCtfOptimisation::Defocus)),
	plane_dof(fitSlope ? 3 : 1),
	reduced_param_count(0),
	fit_slope(fitSlope),
	fixed_a(fixedA),
	fixed_b(fixedB),
	R_rms(1.0),
	K1_ref(1.0)
{
	if (mco.getMode(ModularCtfOptimisation::Defocus) != ModularCtfOptimisation::PerParticle)
	{
		REPORT_ERROR("PlaneCtfOptimisation: wrapped ModularCtfOptimisation must have PerParticle defocus mode.");
	}
	if (mco.hasDefocusPriorActive())
	{
		REPORT_ERROR("PlaneCtfOptimisation: cannot wrap a ModularCtfOptimisation with an active soft defocus prior.");
	}
	if (static_cast<int>(dX.size()) != particle_count || static_cast<int>(dY.size()) != particle_count)
	{
		REPORT_ERROR("PlaneCtfOptimisation: coordinate vector size mismatch with particle_count.");
	}

	reduced_param_count = plane_dof + (full_param_count - particle_count);

	const std::vector<double>& partK1 = mco.getPartK1();
	K1_ref = 1.0;
	for (int p = 0; p < particle_count; p++)
	{
		if (std::isfinite(partK1[p]) && partK1[p] > 0.0)
		{
			K1_ref = partK1[p];
			break;
		}
	}

	double sum_r2 = 0.0;
	for (int p = 0; p < particle_count; p++)
	{
		sum_r2 += dX[p] * dX[p] + dY[p] * dY[p];
	}
	const double mean_r2 = (particle_count > 0) ? (sum_r2 / static_cast<double>(particle_count)) : 0.0;
	R_rms = std::max(std::sqrt(mean_r2), 1.0);

	r_k1.resize(particle_count);
	xi.resize(particle_count);
	eta.resize(particle_count);
	fixed_slope_dz.resize(particle_count);

	const double inv_R = 1.0 / R_rms;
	for (int p = 0; p < particle_count; p++)
	{
		const double k1p = (std::isfinite(partK1[p]) && partK1[p] > 0.0) ? partK1[p] : K1_ref;
		r_k1[p] = k1p / K1_ref;
		xi[p]   = r_k1[p] * (dX[p] * inv_R);
		eta[p]  = r_k1[p] * (dY[p] * inv_R);
		fixed_slope_dz[p] = -k1p * (fixed_a * dX[p] + fixed_b * dY[p]);
	}

	scratchX.resize(full_param_count, 0.0);
	scratchGx.resize(full_param_count, 0.0);
}

std::vector<double> PlaneCtfOptimisation::pack(
	double a, double b, double c, const std::vector<double>& x_full) const
{
	if (static_cast<int>(x_full.size()) != full_param_count)
	{
		REPORT_ERROR("PlaneCtfOptimisation::pack: x_full size mismatch.");
	}

	std::vector<double> u(reduced_param_count, 0.0);
	if (fit_slope)
	{
		u[0] = -K1_ref * R_rms * a;
		u[1] = -K1_ref * R_rms * b;
		u[2] = -K1_ref * c;
	}
	else
	{
		u[0] = -K1_ref * c;
	}

	int dst = plane_dof;
	for (int i = 0; i < dz_offset; i++)
	{
		u[dst++] = x_full[i];
	}
	for (int i = dz_offset + particle_count; i < full_param_count; i++)
	{
		u[dst++] = x_full[i];
	}

	return u;
}

void PlaneCtfOptimisation::unpack(
	const std::vector<double>& u, std::vector<double>& x_full) const
{
	if (static_cast<int>(u.size()) != reduced_param_count)
	{
		REPORT_ERROR("PlaneCtfOptimisation::unpack: u size mismatch.");
	}
	if (static_cast<int>(x_full.size()) != full_param_count)
	{
		x_full.resize(full_param_count);
	}

	int src = plane_dof;
	for (int i = 0; i < dz_offset; i++)
	{
		x_full[i] = u[src++];
	}

	if (fit_slope)
	{
		const double a_tilde = u[0];
		const double b_tilde = u[1];
		const double c_tilde = u[2];
		for (int p = 0; p < particle_count; p++)
		{
			x_full[dz_offset + p] = xi[p] * a_tilde + eta[p] * b_tilde + r_k1[p] * c_tilde;
		}
	}
	else
	{
		const double c_tilde = u[0];
		for (int p = 0; p < particle_count; p++)
		{
			x_full[dz_offset + p] = fixed_slope_dz[p] + r_k1[p] * c_tilde;
		}
	}

	for (int i = dz_offset + particle_count; i < full_param_count; i++)
	{
		x_full[i] = u[src++];
	}
}

void PlaneCtfOptimisation::extractPlaneCoeffs(
	const std::vector<double>& u, double& a, double& b, double& c) const
{
	if (static_cast<int>(u.size()) != reduced_param_count)
	{
		REPORT_ERROR("PlaneCtfOptimisation::extractPlaneCoeffs: u size mismatch.");
	}
	if (fit_slope)
	{
		a = -u[0] / (K1_ref * R_rms);
		b = -u[1] / (K1_ref * R_rms);
		c = -u[2] / K1_ref;
	}
	else
	{
		a = fixed_a;
		b = fixed_b;
		c = -u[0] / K1_ref;
	}
}

double PlaneCtfOptimisation::gradAndValue(
	const std::vector<double>& u, std::vector<double>& gradDest) const
{
	if (static_cast<int>(gradDest.size()) != reduced_param_count)
	{
		gradDest.resize(reduced_param_count);
	}
	if (particle_count == 0)
	{
		std::fill(gradDest.begin(), gradDest.end(), 0.0);
		return 0.0;
	}

	unpack(u, scratchX);
	const double cost = mco.gradAndValue(scratchX, scratchGx);

	if (fit_slope)
	{
		double g_a = 0.0, g_b = 0.0, g_c = 0.0;
		for (int p = 0; p < particle_count; p++)
		{
			const double gdz = scratchGx[dz_offset + p];
			g_a += gdz * xi[p];
			g_b += gdz * eta[p];
			g_c += gdz * r_k1[p];
		}
		gradDest[0] = g_a;
		gradDest[1] = g_b;
		gradDest[2] = g_c;
	}
	else
	{
		double g_c = 0.0;
		for (int p = 0; p < particle_count; p++)
		{
			g_c += scratchGx[dz_offset + p] * r_k1[p];
		}
		gradDest[0] = g_c;
	}

	int dst = plane_dof;
	for (int i = 0; i < dz_offset; i++)
	{
		gradDest[dst++] = scratchGx[i];
	}
	for (int i = dz_offset + particle_count; i < full_param_count; i++)
	{
		gradDest[dst++] = scratchGx[i];
	}

	return cost;
}
