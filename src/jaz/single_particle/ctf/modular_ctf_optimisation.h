#ifndef DIFF_CTF_OPTIMISATION
#define DIFF_CTF_OPTIMISATION

#include <src/jaz/optimization/optimization.h>
#include <src/image.h>
#include <src/jaz/gravis/t2Matrix.h>
#include <src/jaz/single_particle/obs_model.h>
#include <vector>

struct CudaCtfRefineContext;

class ModularCtfOptimisation : public FastDifferentiableOptimization
{
	public:
		
		typedef enum 
		{
			PerParticle          = 0,
			PerMicrograph        = 1,
			Fixed                = 2,
			ModeCount            = 3
		}
		Mode;
		
		typedef enum
		{
			Phase                = 0,
			Defocus              = 1,
			Astigmatism1         = 2,
			Astigmatism2         = 3,
			SphericalAberration  = 4,
			BFactor              = 5,
			ScaleFactor          = 6,
			CtfParamCount        = 7
		}
		CtfParam;

		// Precomputed per-optics-group active pixel table (where freqWgh != 0.0),
		// preserving exact y <= s/2 Nyquist convention and aberrationByGroup(xi,yi) vs frqWghByGroup(yi,xi).
		struct ActivePixelsByGroup
		{
			int box_size = 0;
			int sh = 0;
			bool has_even_zernike = false;
			std::vector<int> pix_idx;       // flat yi * sh + xi
			std::vector<double> w_freq;     // freqWgh * ((xi == 0) ? 1.0 : 2.0)
			std::vector<double> f_freq;     // raw freqWgh (BEFORE Hermitian multiplicity m_k)
			double w_eff = 0.0;             // sum_k w_freq[k]
			double w_eff2 = 0.0;            // sum_k w_freq[k] * f_freq[k]
			std::vector<double> xu2;        // xu * xu
			std::vector<double> yu2;        // yu * yu
			std::vector<double> two_xuyu;   // 2.0 * xu * yu
			std::vector<double> u4;         // (xu^2 + yu^2)^2
			std::vector<double> gamma_off;  // aberrationByGroup[og](xi, yi) when has_even_zernike
		};

		static std::vector<ActivePixelsByGroup> buildActivePixels(
			ObservationModel* obsModel,
			const std::vector<Image<RFLOAT>>& frqWghByGroup);
		
		// Standard CPU constructor (extracts compact P2, OP, O2_sum from obs & pred)
		ModularCtfOptimisation(
			MetaDataTable& mdt,
			ObservationModel* obsModel,
			const std::vector<Image<Complex>>& obs,
			const std::vector<Image<Complex>>& pred,
			const std::vector<Image<RFLOAT>>& frqWghByGroup,
			std::string modeStr,  // <- five characters (from {p,m,f}) indicating whether 
			int num_treads,       //    the phase, defocus, astigmatism, Cs and B/k (in this order)
			                      //    are to be estimated per [p]article, per [m]icrograph or
			                      //    to be kept [f]ixed.
			const std::vector<ActivePixelsByGroup>* precomputedActive = nullptr);

		// Fast constructor accepting pre-extracted compact (P2, OP, O2_sum) arrays
		// (e.g. extracted directly on GPU in Tier 2) and optional GPU L-BFGS context.
		ModularCtfOptimisation(
			MetaDataTable& mdt,
			ObservationModel* obsModel,
			const std::vector<ActivePixelsByGroup>& precomputedActive,
			const std::vector<int>& partOg,
			const std::vector<size_t>& partOffsets,
			std::vector<double>&& compactP2,
			std::vector<double>&& compactOP,
			std::vector<double>&& partO2Sum,
			std::string modeStr,
			int num_treads,
			CudaCtfRefineContext* gpuCtx = nullptr);
		
		double gradAndValue(const std::vector<double> &x, std::vector<double> &gradDest) const override;
		
		std::vector<double> encodeInitial();
		void writeToTable(const std::vector<double> &x);

		// Optional per-particle Gaussian defocus prior (in internal dz = -K1 * z coordinates)
		void setDefocusPrior(const std::vector<double>& dzPlane, const std::vector<double>& alpha);
		void clearDefocusPrior();
		bool hasDefocusPriorActive() const { return hasDefocusPrior; }

		// Stage-1 empirical-Bayes diagnostics in one O(N_act) pass (GPU or host compact arrays)
		void computeStage1DefocusDiagnostics(
			const std::vector<double>& x,
			std::vector<double>& out_E,
			std::vector<double>& out_H,
			std::vector<double>& out_V,
			std::vector<double>& out_K1,
			std::vector<double>& out_Weff,
			std::vector<double>& out_Weff2) const;

		// Evaluate particle p's 1D cost (including active defocus prior if set) at dz_candidate
		double evaluateParticle1DCost(
			int p, const std::vector<double>& x, double dz_candidate) const;

		// Batch-evaluate 1D cost (including active defocus prior if set) for all particles
		// with activeAlpha[p] > 0.0 (uses GPU when gpuCtx != nullptr and RELION_CTF_REG_FAST >= 1).
		void evaluateParticles1DCost(
			const std::vector<double>& x,
			const std::vector<double>& dzCandidates,
			const std::vector<double>& activeAlpha,
			std::vector<double>& outCost) const;

		int getParticleCount() const { return particle_count; }
		int getParamCount() const { return param_count; }
		Mode getMode(CtfParam cp) const { return modes[cp]; }
		int getParamOffset(CtfParam cp) const { return paramOffset[cp]; }
		int getParamParticleStep(CtfParam cp) const { return paramParticleStep[cp]; }
		const std::vector<double>& getPartK1() const { return partK1; }
		const std::vector<int>& getPartOg() const { return partOg; }
		double getParamValue(CtfParam param, const std::vector<double>& x, int p) const
		{
			return readParam(param, x, p);
		}
		
		static bool validateModeString(std::string mode);
		static std::vector<Mode> decodeModes(std::string s);	
		
	protected:

		struct WorkTile
		{
			int p;
			int k_start;
			int k_end;
		};

		struct TileResult
		{
			double e;
			double g[CtfParamCount];
		};

		MetaDataTable& mdt;
		ObservationModel* obsModel;
		
		int particle_count, param_count, num_treads;
		bool has_per_micrograph_param;
		bool use_sparse_tiles;
		unsigned int active_param_mask;
		mutable int gv_self_checks;
		
		std::vector<Mode> modes;
		double paramScale[CtfParamCount];
		
		std::vector<double> initialValues, angpix, partK1;
		int paramOffset[CtfParamCount], paramParticleStep[CtfParamCount];
		
		std::vector<ActivePixelsByGroup> ownedActiveByGroup;
		const std::vector<ActivePixelsByGroup>* activeByGroup;

		std::vector<int> partOg;
		std::vector<size_t> partOffsets;
		std::vector<double> compactP2;
		std::vector<double> compactOP;
		std::vector<double> partO2Sum;
		double totalO2Sum;

		// Optional per-particle defocus prior (active only when explicitly set)
		bool hasDefocusPrior;
		std::vector<double> priorDzPlane;
		std::vector<double> priorAlpha;

		// Deterministic tile schedule for sparse micrographs (particle_count < 2 * num_treads)
		std::vector<WorkTile> workTiles;

		// Reusable scratch buffers (zero heap allocation inside gradAndValue)
		mutable std::vector<double> scratchCost;
		mutable std::vector<double> scratchMgGrad; // [particle_count * CtfParamCount]
		mutable std::vector<TileResult> scratchTileRes;
		mutable std::vector<double> scratchGpuParams; // [particle_count * CtfParamCount]
		mutable std::vector<double> scratchGpuOut;    // [particle_count * 8]

		CudaCtfRefineContext* gpuCtx;

		void initCommon(std::string modeStr);
		void initSchedulesAndScratch();
		void addDefocusPrior(
			const std::vector<double>& x,
			double& total_cost,
			std::vector<double>& gradDest) const;
		inline double readParam(CtfParam param, const std::vector<double> &x, int p) const;
};

inline double ModularCtfOptimisation::readParam(
		CtfParam param, const std::vector<double> &x, int p) const
{
	if (modes[param] == Fixed) 
	{
		return initialValues[CtfParamCount * p + param];
	}
	else
	{
		return x[paramOffset[param] + p * paramParticleStep[param]];
	}
}

// Joint hard-plane (or 1-DOF intercept) wrapper around ModularCtfOptimisation
// using isotropic normalized coordinates u = [a_tilde, b_tilde, c_tilde, other_active_params...]
// (or u = [c_tilde, other_active_params...] when fitSlope == false).
class PlaneCtfOptimisation : public FastDifferentiableOptimization
{
	public:

		PlaneCtfOptimisation(
			const ModularCtfOptimisation& baseOpt,
			const std::vector<double>& dX,
			const std::vector<double>& dY,
			bool fitSlope = true,
			double fixedA = 0.0,
			double fixedB = 0.0);

		double gradAndValue(const std::vector<double>& u, std::vector<double>& gradDest) const override;

		std::vector<double> pack(double a, double b, double c, const std::vector<double>& x_full) const;
		void unpack(const std::vector<double>& u, std::vector<double>& x_full) const;
		void extractPlaneCoeffs(const std::vector<double>& u, double& a, double& b, double& c) const;

		int getReducedParamCount() const { return reduced_param_count; }
		double getRrms() const { return R_rms; }
		double getK1Ref() const { return K1_ref; }
		bool isFittingSlope() const { return fit_slope; }

	private:

		const ModularCtfOptimisation& mco;
		int particle_count;
		int full_param_count;
		int dz_offset;
		int plane_dof;
		int reduced_param_count;
		bool fit_slope;
		double fixed_a;
		double fixed_b;
		double R_rms;
		double K1_ref;

		std::vector<double> r_k1;
		std::vector<double> xi;
		std::vector<double> eta;
		std::vector<double> fixed_slope_dz;

		mutable std::vector<double> scratchX;
		mutable std::vector<double> scratchGx;
};

#endif
