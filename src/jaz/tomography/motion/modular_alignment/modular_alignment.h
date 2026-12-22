#ifndef MODULAR_ALIGNMENT_H
#define MODULAR_ALIGNMENT_H

#include <src/jaz/optimization/optimization.h>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/mesh/mesh_builder.h>
#include <src/jaz/util/log.h>
#include <src/jaz/tomography/motion/trajectory.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/tomography/extraction.h>
#include <src/jaz/tomography/prediction.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/ctf.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/math/Tait_Bryan_angles.h>
#include <src/jaz/math/Gaussian_process.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/image/color_helper.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <src/error.h>
#ifdef _CUDA_ENABLED
#include <src/jaz/cuda/tomo_align_gpu.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <omp.h>

namespace modular_alignment_detail
{
	template<class T>
	inline auto tryComputeAllPositions(
			const T& m,
			const double* x_mot,
			int fc,
			double* deltaOut,
			std::vector<double>& xPackedScratch,
			int num_threads,
			int)
		-> decltype(m.computeAllPositions(x_mot, fc, deltaOut, xPackedScratch, num_threads), bool())
	{
		m.computeAllPositions(x_mot, fc, deltaOut, xPackedScratch, num_threads);
		return true;
	}

	template<class T>
	inline bool tryComputeAllPositions(
			const T&, const double*, int, double*, std::vector<double>&, int, long)
	{
		return false;
	}

	template<class T>
	inline auto tryAccumulateAllDataTermGradients(
			const T& m,
			const double* suffixAll,
			int fc,
			double* target,
			std::vector<double>& gPackedScratch,
			int num_threads,
			int)
		-> decltype(m.accumulateAllDataTermGradients(suffixAll, fc, target, gPackedScratch, num_threads), bool())
	{
		m.accumulateAllDataTermGradients(suffixAll, fc, target, gPackedScratch, num_threads);
		return true;
	}

	template<class T>
	inline bool tryAccumulateAllDataTermGradients(
			const T&, const double*, int, double*, std::vector<double>&, int, long)
	{
		return false;
	}
}

#define ANGLE_SCALE 0.001
#define ALIGN_FIRST_FRAME 1

class CTF;

struct ModularAlignmentSettings
{
	bool constParticles, constAngles, constShifts, perFrame2DDeformation;
	double deformationRegulariser, rangeRegulariser;
};

template<class MotionModel, class DeformationModel2D>
class ModularAlignment : public FastDifferentiableOptimization
{
	public:

		ModularAlignment(
				const std::vector<BufferedImage<double>>& CCs,
				ParticleSet& particleSet,
				const std::vector<ParticleIndex>& partIndices,
				const MotionModel& motionModel,
				const DeformationModel2D& deformationModel2D,
				ModularAlignmentSettings settings,
				const Tomogram& tomogram,
				double paddingFactor,
				int progressBarOffset,
				int num_threads,
				bool verbose,
				int firstFrame,
				int lastFrame);
		

			const MotionModel& motionModel;
			const DeformationModel2D& deformationModel2D;

			const std::vector<BufferedImage<double>>& CCs;  // one frame stack for each particle
			
			std::vector<gravis::d4Matrix> frameProj;        // initial projection matrices
			ParticleSet& particleSet;
			const std::vector<ParticleIndex>& partIndices;

			ModularAlignmentSettings settings;

			double pixelSize, paddingFactor;
			int progressBarOffset, num_threads;

			bool verbose, devMode;
			int fc, pc, mpc, dc, maxRange, firstFrame, lastFrame;

			mutable int lastIterationNumber;

			std::vector<gravis::d3Vector> initialPos;

			std::vector<gravis::d3Vector> originalTrajectory;
			std::vector<gravis::d2Vector> original2DPos;
			std::vector<double> originalCoefficients;
			
			gravis::d4Matrix minusCentre, plusCentre;
			
			

		double gradAndValue(const std::vector<double>& x, std::vector<double>& gradDest) const;

		void printDebuggingInfo(const std::vector<double>& x) const;
			
		std::vector<gravis::d4Matrix> getProjections(
				const std::vector<double>& x,
				const std::vector<int>& frameSequence) const;

		std::vector<gravis::d3Vector> getParticlePositions(
				const std::vector<double>& x) const;

		Trajectory getTrajectory(
				const std::vector<double>& x,
				int p,
				const std::vector<int>& frameSequence) const;

		std::vector<Trajectory> exportTrajectories(
				const std::vector<double>& x,
				const std::vector<int>& frameSequence) const;
		
		void visualiseTrajectories(
				const std::vector<double>& x,
				double scale,
				const std::string& tomo_name,
				const std::string& file_name_root) const;
		
		std::vector<std::vector<double>> get2DDeformations(
				const std::vector<double>& x,
				const std::vector<int>& frameSequence) const;

		void visualise2DDeformations(
				const std::vector<double>& x,
				const gravis::i2Vector& imageSize,
				const gravis::i2Vector& gridSize,
				const std::string& tomo_name,
				const std::string& file_name_root) const;

		void visualiseShifts(
				const std::vector<double>& x,
				const std::string& tomo_name,
				const std::string& file_name_root) const;
				
		
		void report(int iteration, double cost, const std::vector<double>& x) const;
		

		int getParamCount() const
		{
			const int fs = getFrameStride();
			const int ds = settings.perFrame2DDeformation? dc * fc : dc;
			const int ps = settings.constParticles? 0 : 3 * pc;
			
			#if ALIGN_FIRST_FRAME
				return fs * fc
						+ ps
						+ mpc * (fc - 1)
						+ ds;
			#else
				return fs * (fc - 1)
						+ ps
						+ mpc * (fc - 1)
						+ ds;
			#endif
		}

		void printParameters(
				const std::vector<double>& x,
				std::ofstream& stream);

#ifdef _CUDA_ENABLED
		bool enableGpu(
				const relion_tomo::AlignGpuMotionDesc& motionDesc,
				const relion_tomo::AlignGpuDeformDesc& deformDesc,
				bool verboseGpu);
#endif


	protected:

#ifdef _CUDA_ENABLED
		std::unique_ptr<relion_tomo::TomoAlignLbfgsGpuContext> gpuCtx;
		mutable uint64_t gpuEvalCount = 0;
#endif

		// Persistent reusable scratch buffers to avoid per-L-BFGS-eval heap allocations
		mutable std::vector<double> scratch_shared_grad_par;
		mutable std::vector<double> scratch_val_par;
		mutable std::vector<double> scratch_delta_pos;
		mutable std::vector<double> scratch_suffix_dC;
		mutable std::vector<double> scratch_x_packed;
		mutable std::vector<double> scratch_g_packed;

		double gradAndValueStock(
			const std::vector<double>& x,
			std::vector<double>& gradDest,
			const std::vector<gravis::d4Matrix>& P,
			const std::vector<gravis::d4Matrix>& P_phi,
			const std::vector<gravis::d4Matrix>& P_theta,
			const std::vector<gravis::d4Matrix>& P_psi) const;

		double gradAndValueCpu(
			const std::vector<double>& x,
			std::vector<double>& gradDest,
			const std::vector<gravis::d4Matrix>& P,
			const std::vector<gravis::d4Matrix>& P_phi,
			const std::vector<gravis::d4Matrix>& P_theta,
			const std::vector<gravis::d4Matrix>& P_psi) const;

		void buildHostFrameMatrices(
			const std::vector<double>& x,
			std::vector<gravis::d4Matrix>& P,
			std::vector<gravis::d4Matrix>& P_phi,
			std::vector<gravis::d4Matrix>& P_theta,
			std::vector<gravis::d4Matrix>& P_psi) const;

		inline int getFrameStride() const
		{
			int out = 0;

			if (!settings.constAngles) out += 3;
			if (!settings.constShifts) out += 2;

			return out;
		}
		
		inline int getAlignmentBlockOffset() const
		{
			return 0;
		}
		
		inline int getPositionsBlockOffset(int fs) const
		{
			#if ALIGN_FIRST_FRAME
				return fs * fc;
			#else
				return fs * (fc - 1);
			#endif
		}
		
		inline int getMotionBlockOffset(int fs) const
		{
			#if ALIGN_FIRST_FRAME
				return fs * fc + (settings.constParticles? 0 : 3 * pc);
			#else
				return fs * (fc - 1) + (settings.constParticles? 0 : 3 * pc);
			#endif
		}
		
		inline int get2DDeformationsBlockOffset(int fs) const
		{
			#if ALIGN_FIRST_FRAME
				return fs * fc + (settings.constParticles? 0 : 3 * pc) + mpc * (fc - 1);
			#else
				return fs * (fc - 1) + (settings.constParticles? 0 : 3 * pc) + mpc * (fc - 1);
			#endif
		}

		inline void readViewParams(
			const std::vector<double>& x, int f,
			double& phi, double& theta, double& psi,
			double& dx, double& dy) const;
};

template<class MotionModel, class DeformationModel2D>
ModularAlignment<MotionModel, DeformationModel2D>::ModularAlignment(
		const std::vector<BufferedImage<double>>& CCs,
		ParticleSet& particleSet,
		const std::vector<ParticleIndex>& partIndices,
		const MotionModel& motionModel,
		const DeformationModel2D& deformationModel2D,
		ModularAlignmentSettings settings,
		const Tomogram& tomogram,
		double paddingFactor,
		int progressBarOffset,
		int num_threads,
		bool verbose,
		int firstFrame,
		int lastFrame)
:	
	motionModel(motionModel),
	deformationModel2D(deformationModel2D),
	CCs(CCs),
	particleSet(particleSet),
	partIndices(partIndices),
	settings(settings),
	pixelSize(tomogram.optics.pixelSize),
	paddingFactor(paddingFactor),
	progressBarOffset(progressBarOffset),
	num_threads(num_threads),
	verbose(verbose),
	devMode(false),
	fc(tomogram.frameCount),
	pc(partIndices.size()),
	mpc(motionModel.getParameterCount()),
	dc(deformationModel2D.getParameterCount()),
	maxRange(CCs[0].xdim / (2 * paddingFactor) - 3), // CCs are padded by 3 pixels
	firstFrame(firstFrame),
	lastFrame(lastFrame),
	lastIterationNumber(0)
{	
	frameProj.resize(fc);
	
	for (int ft = 0; ft < fc; ft++)
	{
		const int ff = tomogram.frameSequence[ft];
		frameProj[ft] = tomogram.projectionMatrices[ff];
	}
	
	initialPos.resize(pc);
	
	for (int p = 0; p < pc; p++)
	{
		initialPos[p] = particleSet.getPosition(partIndices[p], tomogram.centre);
	}
	
	const gravis::d3Vector tomoCentre = tomogram.centre;
	
	minusCentre = gravis::d4Matrix(
			1, 0, 0, -tomoCentre.x, 
			0, 1, 0, -tomoCentre.y, 
			0, 0, 1, -tomoCentre.z, 
			0, 0, 0, 1 );
	
	plusCentre = gravis::d4Matrix(
			1, 0, 0, tomoCentre.x, 
			0, 1, 0, tomoCentre.y, 
			0, 0, 1, tomoCentre.z, 
			0, 0, 0, 1 );

	originalTrajectory.resize(pc*fc);
	original2DPos.resize(pc*fc);

	for (int p = 0; p < pc; p++)
	{
		const std::vector<gravis::d3Vector> traj = particleSet.getTrajectoryInPixels(
			partIndices[p], fc, tomogram.centre, tomogram.optics.pixelSize);

		for (int ft = 0; ft < fc; ft++)
		{
			const int ff = tomogram.frameSequence[ft];

			originalTrajectory[fc*p + ft] = traj[ff];
			original2DPos[fc*p + ft] = tomogram.projectPoint(traj[ff], ff);

			/*if (p==0 && ft<5)
			{
				std::cout << std::setw(11) << std::setprecision(10);
				tomogram.projectPointDebug(traj[ff], ff);
			}*/
		}

	}

	originalCoefficients.resize(getParamCount(), 0.0);

	const bool do_motion = mpc > 0;
	const bool do_deformation = dc > 0;

	const int fs = getFrameStride();
	const int pos_block = getPositionsBlockOffset(fs);
	const int mot_block = getMotionBlockOffset(fs);
	const int def_block = get2DDeformationsBlockOffset(fs);

	if (do_motion)
	{}

	if (do_deformation && tomogram.hasDeformations)
	{
		if (settings.perFrame2DDeformation)
		{
			for (int ft = 0; ft < fc; ft++)
			{
				const int ff = tomogram.frameSequence[ft];
				const int def_block_f = def_block + ft * dc;

				const double* coeffs = tomogram.imageDeformations[ff]->getCoefficients();

				for (int i = 0; i < dc; i++)
				{
					originalCoefficients[def_block_f + i] = coeffs[i];
				}
			}
		}
		else // average the previous deformations over all frames (this will compromise the early frames)
		{
			std::vector<double> average_coefficients(dc, 0.0);

			for (int ft = 0; ft < fc; ft++)
			{
				const int ff = tomogram.frameSequence[ft];
				const double* coeffs = tomogram.imageDeformations[ff]->getCoefficients();

				for (int i = 0; i < dc; i++)
				{
					average_coefficients[i] += coeffs[i];
				}
			}

			for (int i = 0; i < dc; i++)
			{
				originalCoefficients[def_block + i] = average_coefficients[i] / fc;
			}
		}
	}

	if (this->lastFrame < 0) this->lastFrame = fc - 1;
}

/*
	Parameter Layout:
	
	0:                                  ([phi, theta, psi], [dx, dy]) * fc           frame alignment: fs * fc
	fs * fc:                             [dx0, dy0, dz0]  *  pc;                     static part. shifts: 3 * pc
	fs * fc + 3 * pc:                    [b0x, b0y, b0z][b1x, ..., bBz] * (fc-1);    motion: mpc * (fc - 1)
	fs * fc + 3 * pc + (fc - 1) * dc:    [def.x, def.y];                             deformation: dc or dc * fc
	
	fs * fc  +  3 * pc  +  mpc * (fc - 1)  +  dc * (fc||1)           total
*/

template<class MotionModel, class DeformationModel2D>
double ModularAlignment<MotionModel, DeformationModel2D>::gradAndValueStock(
        const std::vector<double>& x,
        std::vector<double>& gradDest,
        const std::vector<gravis::d4Matrix>& P,
        const std::vector<gravis::d4Matrix>& P_phi,
        const std::vector<gravis::d4Matrix>& P_theta,
        const std::vector<gravis::d4Matrix>& P_psi) const
{
	const int fs = getFrameStride();
	const int xs = x.size();
	const int data_pad = 512;
	const int step_grad = xs + data_pad;
	const int step_frame = fc + data_pad;
	const int pos_block = getPositionsBlockOffset(fs);
	const int mot_block = getMotionBlockOffset(fs);
	const int def_block = get2DDeformationsBlockOffset(fs);
	const bool stockCompat = relion_tomo::stockBugCompat();

	std::vector<double> grad_par(step_grad * num_threads, 0.0);
	std::vector<double> val_par(data_pad * num_threads, 0.0);
	std::vector<gravis::d3Vector> dC_dPos(step_frame * num_threads, gravis::d3Vector(0.0, 0.0, 0.0));

	#pragma omp parallel for num_threads(num_threads)
	for (int p = 0; p < pc; p++)
	{
		const int th = omp_get_thread_num();

		gravis::d3Vector shift = settings.constParticles?
			gravis::d3Vector(0.0, 0.0, 0.0) :
			gravis::d3Vector(x[pos_block + 3*p], x[pos_block + 3*p+1], x[pos_block + 3*p+2]);

		for (int f = firstFrame; f <= lastFrame; f++)
		{
			const gravis::d4Vector pos4(initialPos[p] + shift);

			const gravis::d2Vector p0 = original2DPos[p*fc + f];
			const gravis::d2Vector pl = (P[f] * pos4).xy();
			
			const int def_block_f = def_block + (settings.perFrame2DDeformation? f * dc : 0);
			
			gravis::d2Vector def, def_x, def_y;
			deformationModel2D.computeShiftAndGradient(pl, &x[def_block_f], def, def_x, def_y);

			const gravis::d2Vector p1 = pl + def;
			
			const gravis::d2Vector dp = p1 - p0;

			const bool pad_by_3 = true;

			const double dx_img = (dp.x + maxRange) * paddingFactor + (pad_by_3? 3 : 0);
			const double dy_img = (dp.y + maxRange) * paddingFactor + (pad_by_3? 3 : 0);
			

			gravis::d3Vector g0(0.0, 0.0, 0.0);

			if (   dx_img > 1 && dx_img < CCs[p].xdim - 2
				&& dy_img > 1 && dy_img < CCs[p].ydim - 2 )
			{
				const gravis::d3Vector gv =
					Interpolation::cubicXYGradAndValue_raw(CCs[p], dx_img, dy_img, f);
				if (!stockCompat)
				{
					g0.x -= ((double)paddingFactor) * gv.x;
					g0.y -= ((double)paddingFactor) * gv.y;
					g0.z -= gv.z;
				}
				else
				{
					g0 -= ((double)paddingFactor) * gv;
				}
			}

			const double dpl = dp.length();

			if (dpl > maxRange)
			{
				const double lambda = settings.rangeRegulariser;
				const double d = dpl - maxRange;

				g0.z += lambda * d * d;

				g0.x += 2.0 * lambda * d * dp.x / dpl;
				g0.y += 2.0 * lambda * d * dp.y / dpl;
			}

			val_par[th*data_pad] += g0.z;
			
			const gravis::d2Vector g = deformationModel2D.transformImageGradient(
						g0.xy(), def_x, def_y);
			
			deformationModel2D.updateDataTermGradient(
						pl, g0.xy(), &x[def_block_f], &grad_par[th*step_grad + def_block_f]);


			const gravis::d2Vector pl_phi   = (P_phi[f]   * pos4).xy();
			const gravis::d2Vector pl_theta = (P_theta[f] * pos4).xy();
			const gravis::d2Vector pl_psi   = (P_psi[f]   * pos4).xy();

			if (ALIGN_FIRST_FRAME || f > 0)
			{
				int offset = ALIGN_FIRST_FRAME? fs * f : fs * (f - 1);

				if (!settings.constAngles)
				{
					grad_par[th*step_grad + offset    ]  +=  ANGLE_SCALE * (pl_phi.x   * g.x  +  pl_phi.y   * g.y);
					grad_par[th*step_grad + offset + 1]  +=  ANGLE_SCALE * (pl_theta.x * g.x  +  pl_theta.y * g.y);
					grad_par[th*step_grad + offset + 2]  +=  ANGLE_SCALE * (pl_psi.x   * g.x  +  pl_psi.y   * g.y);

					offset += 3;
				}

				if (!settings.constShifts)
				{
					grad_par[th*step_grad + offset    ]  +=  g.x;
					grad_par[th*step_grad + offset + 1]  +=  g.y;
				}
			}

			if (!settings.constParticles)
			{
				const gravis::d3Vector dC_dPos_f(
					P[f](0,0) * g.x  +  P[f](1,0) * g.y,
					P[f](0,1) * g.x  +  P[f](1,1) * g.y,
					P[f](0,2) * g.x  +  P[f](1,2) * g.y);

				dC_dPos[th*step_frame + f] = dC_dPos_f;

				grad_par[th*step_grad + pos_block + 3*p    ]  +=  dC_dPos_f.x;
				grad_par[th*step_grad + pos_block + 3*p + 1]  +=  dC_dPos_f.y;
				grad_par[th*step_grad + pos_block + 3*p + 2]  +=  dC_dPos_f.z;

				if (f < fc-1)
				{
					motionModel.updatePosition(&x[mot_block + f*mpc], p, shift);
				}
			}
		}

		if (!settings.constParticles)
		{
			motionModel.updateDataTermGradient(
				&dC_dPos[th*step_frame], p, fc, 
				&grad_par[th*step_grad + mot_block]);
		}
	}

	double cost = 0.0;

	for (int th = 0; th < num_threads; th++)
	{
		cost += val_par[th*data_pad];
	}

	for (int i = 0; i < xs; i++)
	{
		gradDest[i] = 0.0;
	}

	for (int th = 0; th < num_threads; th++)
	for (int i = 0; i < xs; i++)
	{
		gradDest[i] += grad_par[th*step_grad + i];
	}

	if (!settings.constParticles)
	{
		cost += motionModel.computePriorValueAndGradient(
			&x[mot_block], fc, &gradDest[mot_block]);
	}
	
	if (settings.deformationRegulariser > 0.0)
	{
		if (settings.perFrame2DDeformation)
		{
			for (int f = 0; f < fc; f++)
			{
				const int def_block_f = def_block + f * dc;
				
				cost += deformationModel2D.computePriorValueAndGradient(
					settings.deformationRegulariser,
					&x[def_block_f],
					&gradDest[def_block_f]);
			}
		}
		else
		{
			cost += deformationModel2D.computePriorValueAndGradient(
				settings.deformationRegulariser,
				&x[def_block],
				&gradDest[def_block]);
		}
	}

	return cost;
}

#ifdef _CUDA_ENABLED
template<class MotionModel, class DeformationModel2D>
bool ModularAlignment<MotionModel, DeformationModel2D>::enableGpu(
		const relion_tomo::AlignGpuMotionDesc& motionDesc,
		const relion_tomo::AlignGpuDeformDesc& deformDesc,
		bool verboseGpu)
{
	gpuCtx.reset();
	gpuEvalCount = 0;

	if (pc <= 0 || fc <= 0 || CCs.empty() ||
	    relion_tomo::stockBugCompat() || relion_tomo::alignGpuMode() == 0)
	{
		return false;
	}

	const int fs = getFrameStride();
	relion_tomo::AlignGpuLbfgsConfig cfg;
	cfg.pc = pc;
	cfg.fc = fc;
	cfg.diam = CCs[0].xdim;
	cfg.firstFrame = firstFrame;
	cfg.lastFrame = lastFrame;
	cfg.fs = fs;
	cfg.xs = getParamCount();
	cfg.posBlock = getPositionsBlockOffset(fs);
	cfg.motBlock = getMotionBlockOffset(fs);
	cfg.defBlock = get2DDeformationsBlockOffset(fs);
	cfg.mpc = mpc;
	cfg.dc = dc;
	cfg.constParticles = settings.constParticles;
	cfg.constAngles = settings.constAngles;
	cfg.constShifts = settings.constShifts;
	cfg.perFrame2DDeformation = settings.perFrame2DDeformation;
	cfg.alignFirstFrame = (ALIGN_FIRST_FRAME != 0);
	cfg.maxRange = maxRange;
	cfg.paddingFactor = paddingFactor;
	cfg.rangeRegulariser = settings.rangeRegulariser;
	cfg.angleScale = ANGLE_SCALE;
	cfg.motion = motionDesc;
	cfg.deform = deformDesc;

	std::unique_ptr<relion_tomo::TomoAlignLbfgsGpuContext> ctx(
			new relion_tomo::TomoAlignLbfgsGpuContext());
	if (!ctx->init(cfg, CCs, initialPos, original2DPos, frameProj, minusCentre, plusCentre, verboseGpu))
	{
		return false;
	}

	gpuCtx = std::move(ctx);
	return true;
}
#endif

template<class MotionModel, class DeformationModel2D>
void ModularAlignment<MotionModel, DeformationModel2D>::buildHostFrameMatrices(
        const std::vector<double>& x,
        std::vector<gravis::d4Matrix>& P,
        std::vector<gravis::d4Matrix>& P_phi,
        std::vector<gravis::d4Matrix>& P_theta,
        std::vector<gravis::d4Matrix>& P_psi) const
{
	P.resize(fc);
	P_phi.resize(fc);
	P_theta.resize(fc);
	P_psi.resize(fc);

	for (int f = 0; f < fc; f++)
	{
		double phi, theta, psi, dx, dy;

		readViewParams(x, f, phi, theta, psi, dx, dy);

		const gravis::d4Matrix Q =
				TaitBryan::anglesToMatrix4(phi, theta, psi);

		gravis::t4Vector<gravis::d3Matrix> dQ =
				TaitBryan::anglesToMatrixAndDerivatives(phi, theta, psi);

		gravis::d4Matrix Q_phi(dQ[0]);
		gravis::d4Matrix Q_theta(dQ[1]);
		gravis::d4Matrix Q_psi(dQ[2]);

		Q_phi(3,3) = 0.0;
		Q_theta(3,3) = 0.0;
		Q_psi(3,3) = 0.0;

		const gravis::d4Matrix centProj = minusCentre * frameProj[f];

		P[f] = plusCentre * Q * centProj;

		P_phi[f]   = plusCentre * Q_phi   * centProj;
		P_theta[f] = plusCentre * Q_theta * centProj;
		P_psi[f]   = plusCentre * Q_psi   * centProj;

		P[f](0,3) += dx;
		P[f](1,3) += dy;
	}
}

template<class MotionModel, class DeformationModel2D>
double ModularAlignment<MotionModel, DeformationModel2D>::gradAndValue(
        const std::vector<double>& x, std::vector<double>& gradDest) const
{
	const int fs = getFrameStride();
	const int xs = x.size();
	const int mot_block = getMotionBlockOffset(fs);
	const int def_block = get2DDeformationsBlockOffset(fs);

	for (int i = 0; i < xs; i++)
	{
		if (!(x[i] == x[i])) // reject NaNs
		{
			return std::numeric_limits<double>::max();
		}
	}

#ifdef _CUDA_ENABLED
	if (gpuCtx && gpuCtx->isInitialized())
	{
		const int gpuMode = relion_tomo::alignGpuMode();
		const int gpuOptMode = relion_tomo::tomoAlignGpuOptMode();
		const uint64_t evalIdx = gpuEvalCount++;
		const bool doGpuSelfCheck = (gpuMode == 2) && (evalIdx < 3 || (evalIdx % 64) == 0);
		const bool doOptSelfCheck = (gpuOptMode == 2) && (evalIdx < 3 || (evalIdx % 64) == 0);

		std::vector<gravis::d4Matrix> P, P_phi, P_theta, P_psi;
		bool hostMatsBuilt = false;

		double cost = 0.0;
		if (gpuOptMode == 0)
		{
			buildHostFrameMatrices(x, P, P_phi, P_theta, P_psi);
			hostMatsBuilt = true;
			cost = gpuCtx->evalDataTerm(x, P, P_phi, P_theta, P_psi, gradDest);
		}
		else
		{
			cost = gpuCtx->evalDataTerm(x, gradDest);

			if (doOptSelfCheck)
			{
				buildHostFrameMatrices(x, P, P_phi, P_theta, P_psi);
				hostMatsBuilt = true;

				std::vector<double> legacyGrad(xs, 0.0);
				const double legacyCost = gpuCtx->evalDataTerm(x, P, P_phi, P_theta, P_psi, legacyGrad);

				if (!std::isfinite(cost) || !std::isfinite(legacyCost))
				{
					REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU_OPT self-check non-finite cost: opt="
						<< cost << ", legacy=" << legacyCost << ", eval=" << evalIdx);
				}
				const double costRel = std::abs(cost - legacyCost) / std::max(1.0, std::abs(legacyCost));
				if (!std::isfinite(costRel) || !(costRel <= 1e-11))
				{
					REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU_OPT self-check cost mismatch: rel_err="
						<< costRel << ", opt=" << cost << ", legacy=" << legacyCost << ", eval=" << evalIdx);
				}

				double maxGradDiff = 0.0;
				double maxGradRef = 0.0;
				for (int i = 0; i < xs; i++)
				{
					if (!std::isfinite(gradDest[i]) || !std::isfinite(legacyGrad[i]))
					{
						REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU_OPT self-check non-finite grad at idx="
							<< i << ", eval=" << evalIdx);
					}
					const double ad = std::abs(gradDest[i] - legacyGrad[i]);
					const double ar = std::abs(legacyGrad[i]);
					if (ad > maxGradDiff) maxGradDiff = ad;
					if (ar > maxGradRef) maxGradRef = ar;
				}
				const double gradRel = maxGradDiff / std::max(1.0, maxGradRef);
				const double gradTol = 1e-11 * std::max(1.0, maxGradRef) + 1e-13 * std::abs(legacyCost);
				if (!std::isfinite(maxGradDiff) || !(maxGradDiff <= gradTol))
				{
					REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU_OPT self-check grad mismatch: maxDiff="
						<< maxGradDiff << ", rel_err=" << gradRel << ", tol=" << gradTol
						<< ", maxRef=" << maxGradRef << ", legacyCost=" << legacyCost
						<< ", eval=" << evalIdx);
				}
			}
		}

		if (!settings.constParticles)
		{
			cost += motionModel.computePriorValueAndGradient(
				&x[mot_block], fc, &gradDest[mot_block]);
		}

		if (settings.deformationRegulariser > 0.0)
		{
			if (settings.perFrame2DDeformation)
			{
				for (int f = 0; f < fc; f++)
				{
					const int def_block_f = def_block + f * dc;

					cost += deformationModel2D.computePriorValueAndGradient(
						settings.deformationRegulariser,
						&x[def_block_f],
						&gradDest[def_block_f]);
				}
			}
			else
			{
				cost += deformationModel2D.computePriorValueAndGradient(
					settings.deformationRegulariser,
					&x[def_block],
					&gradDest[def_block]);
			}
		}

		if (doGpuSelfCheck)
		{
			if (!hostMatsBuilt)
			{
				buildHostFrameMatrices(x, P, P_phi, P_theta, P_psi);
				hostMatsBuilt = true;
			}

			std::vector<double> refGrad(xs, 0.0);
			const double refCost = gradAndValueCpu(x, refGrad, P, P_phi, P_theta, P_psi);

			if (!std::isfinite(cost) || !std::isfinite(refCost))
			{
				REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU self-check non-finite cost: gpu="
					<< cost << ", cpu=" << refCost << ", eval=" << evalIdx);
			}

			const double costRel = std::abs(cost - refCost) / std::max(1.0, std::abs(refCost));
			if (!std::isfinite(costRel) || !(costRel <= 1e-10))
			{
				REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU self-check cost mismatch: rel_err="
					<< costRel << ", gpu=" << cost << ", cpu=" << refCost << ", eval=" << evalIdx);
			}

			double maxGradDiff = 0.0;
			double maxGradRef = 0.0;
			for (int i = 0; i < xs; i++)
			{
				if (!std::isfinite(gradDest[i]) || !std::isfinite(refGrad[i]))
				{
					REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU self-check non-finite grad at idx="
						<< i << ", eval=" << evalIdx);
				}
				const double ad = std::abs(gradDest[i] - refGrad[i]);
				const double ar = std::abs(refGrad[i]);
				if (ad > maxGradDiff) maxGradDiff = ad;
				if (ar > maxGradRef) maxGradRef = ar;
			}
			const double gradTol = 1e-9 * std::max(1.0, maxGradRef) + 1e-11 * std::abs(refCost);
			if (!std::isfinite(maxGradDiff) || !(maxGradDiff <= gradTol))
			{
				REPORT_ERROR_STR("ModularAlignment::gradAndValue GPU self-check grad mismatch: maxDiff="
					<< maxGradDiff << ", tol=" << gradTol << ", maxRef=" << maxGradRef
					<< ", refCost=" << refCost << ", eval=" << evalIdx);
			}
		}

		return cost;
	}
#endif

	std::vector<gravis::d4Matrix> P, P_phi, P_theta, P_psi;
	buildHostFrameMatrices(x, P, P_phi, P_theta, P_psi);
	return gradAndValueCpu(x, gradDest, P, P_phi, P_theta, P_psi);
}

template<class MotionModel, class DeformationModel2D>
double ModularAlignment<MotionModel, DeformationModel2D>::gradAndValueCpu(
        const std::vector<double>& x,
        std::vector<double>& gradDest,
        const std::vector<gravis::d4Matrix>& P,
        const std::vector<gravis::d4Matrix>& P_phi,
        const std::vector<gravis::d4Matrix>& P_theta,
        const std::vector<gravis::d4Matrix>& P_psi) const
{
	const int fs = getFrameStride();
	const int xs = x.size();
	const int data_pad = 64;
	const int pos_block = getPositionsBlockOffset(fs);
	const int mot_block = getMotionBlockOffset(fs);
	const int def_block = get2DDeformationsBlockOffset(fs);

	const int optMode = relion_tomo::cpuOptMode();
	if (optMode == 0)
	{
		return gradAndValueStock(x, gradDest, P, P_phi, P_theta, P_psi);
	}

	const bool stockCompat = relion_tomo::stockBugCompat();
	const int frame_size = pos_block;
	const int def_size = xs - def_block;
	const int shared_size = frame_size + def_size;
	const int shared_stride = shared_size + data_pad;

	const bool hasMotion = (!settings.constParticles && mpc > 0 && fc > 1);
	bool usedBatchMotion = false;

	if (hasMotion)
	{
		const size_t pfSize = (size_t)pc * (size_t)(fc - 1) * 3;
		if (scratch_delta_pos.size() < pfSize) scratch_delta_pos.resize(pfSize);
		if (scratch_suffix_dC.size() < pfSize) scratch_suffix_dC.resize(pfSize);

		usedBatchMotion = modular_alignment_detail::tryComputeAllPositions(
			motionModel, &x[mot_block], fc, scratch_delta_pos.data(),
			scratch_x_packed, num_threads, 0);
	}

	if (hasMotion && !usedBatchMotion)
	{
		// Fallback for any custom MotionModel lacking batch helpers
		const double cost = gradAndValueStock(x, gradDest, P, P_phi, P_theta, P_psi);
		return cost;
	}

	const size_t sharedTotal = (size_t)shared_stride * (size_t)num_threads;
	if (scratch_shared_grad_par.size() < sharedTotal)
	{
		scratch_shared_grad_par.resize(sharedTotal);
	}
	std::fill(scratch_shared_grad_par.begin(), scratch_shared_grad_par.begin() + sharedTotal, 0.0);

	const size_t valTotal = (size_t)data_pad * (size_t)num_threads;
	if (scratch_val_par.size() < valTotal)
	{
		scratch_val_par.resize(valTotal);
	}
	std::fill(scratch_val_par.begin(), scratch_val_par.begin() + valTotal, 0.0);

	std::fill(gradDest.begin(), gradDest.end(), 0.0);

	const int nm = (fc > 1) ? (fc - 1) : 0;

	#pragma omp parallel for num_threads(num_threads)
	for (int p = 0; p < pc; p++)
	{
		const int th = omp_get_thread_num();
		double* th_frame_grad = &scratch_shared_grad_par[(size_t)th * shared_stride];
		double* th_def_grad   = th_frame_grad + frame_size;

		gravis::d3Vector shift = settings.constParticles?
			gravis::d3Vector(0.0, 0.0, 0.0) :
			gravis::d3Vector(x[pos_block + 3*p], x[pos_block + 3*p+1], x[pos_block + 3*p+2]);

		double pos_gx = 0.0, pos_gy = 0.0, pos_gz = 0.0;
		double local_val = 0.0;

		double* sRow = nullptr;
		const double* dRow = nullptr;
		if (hasMotion)
		{
			sRow = scratch_suffix_dC.data() + (size_t)p * (size_t)nm * 3;
			dRow = scratch_delta_pos.data() + (size_t)p * (size_t)nm * 3;
			std::fill(sRow, sRow + 3 * nm, 0.0);
		}

		for (int f = firstFrame; f <= lastFrame; f++)
		{
			const gravis::d4Vector pos4(initialPos[p] + shift);

			const gravis::d2Vector p0 = original2DPos[p*fc + f];
			const gravis::d2Vector pl = (P[f] * pos4).xy();
			
			const int def_rel_f = settings.perFrame2DDeformation ? (f * dc) : 0;
			const int def_block_f = def_block + def_rel_f;
			
			gravis::d2Vector def, def_x, def_y;
			deformationModel2D.computeShiftAndGradient(pl, &x[def_block_f], def, def_x, def_y);

			const gravis::d2Vector p1 = pl + def;
			
			const gravis::d2Vector dp = p1 - p0;

			const bool pad_by_3 = true;

			const double dx_img = (dp.x + maxRange) * paddingFactor + (pad_by_3? 3 : 0);
			const double dy_img = (dp.y + maxRange) * paddingFactor + (pad_by_3? 3 : 0);
			

			gravis::d3Vector g0(0.0, 0.0, 0.0);

			if (   dx_img > 1 && dx_img < CCs[p].xdim - 2
				&& dy_img > 1 && dy_img < CCs[p].ydim - 2 )
			{
				const gravis::d3Vector gv =
					Interpolation::cubicXYGradAndValue_raw(CCs[p], dx_img, dy_img, f);
				if (!stockCompat)
				{
					g0.x -= ((double)paddingFactor) * gv.x;
					g0.y -= ((double)paddingFactor) * gv.y;
					g0.z -= gv.z;
				}
				else
				{
					g0 -= ((double)paddingFactor) * gv;
				}
			}

			const double dpl = dp.length();

			if (dpl > maxRange)
			{
				const double lambda = settings.rangeRegulariser;
				const double d = dpl - maxRange;

				g0.z += lambda * d * d;

				g0.x += 2.0 * lambda * d * dp.x / dpl;
				g0.y += 2.0 * lambda * d * dp.y / dpl;
			}

			local_val += g0.z;
			
			const gravis::d2Vector g = deformationModel2D.transformImageGradient(
						g0.xy(), def_x, def_y);
			
			deformationModel2D.updateDataTermGradient(
						pl, g0.xy(), &x[def_block_f], &th_def_grad[def_rel_f]);


			const gravis::d2Vector pl_phi   = (P_phi[f]   * pos4).xy();
			const gravis::d2Vector pl_theta = (P_theta[f] * pos4).xy();
			const gravis::d2Vector pl_psi   = (P_psi[f]   * pos4).xy();

			if (ALIGN_FIRST_FRAME || f > 0)
			{
				int offset = ALIGN_FIRST_FRAME? fs * f : fs * (f - 1);

				if (!settings.constAngles)
				{
					th_frame_grad[offset    ]  +=  ANGLE_SCALE * (pl_phi.x   * g.x  +  pl_phi.y   * g.y);
					th_frame_grad[offset + 1]  +=  ANGLE_SCALE * (pl_theta.x * g.x  +  pl_theta.y * g.y);
					th_frame_grad[offset + 2]  +=  ANGLE_SCALE * (pl_psi.x   * g.x  +  pl_psi.y   * g.y);

					offset += 3;
				}

				if (!settings.constShifts)
				{
					th_frame_grad[offset    ]  +=  g.x;
					th_frame_grad[offset + 1]  +=  g.y;
				}
			}

			if (!settings.constParticles)
			{
				const double dcx = P[f](0,0) * g.x  +  P[f](1,0) * g.y;
				const double dcy = P[f](0,1) * g.x  +  P[f](1,1) * g.y;
				const double dcz = P[f](0,2) * g.x  +  P[f](1,2) * g.y;

				pos_gx += dcx;
				pos_gy += dcy;
				pos_gz += dcz;

				if (hasMotion)
				{
					if (f >= 1)
					{
						const int mIdx = 3 * (f - 1);
						sRow[mIdx    ] = dcx;
						sRow[mIdx + 1] = dcy;
						sRow[mIdx + 2] = dcz;
					}

					if (f < fc - 1)
					{
						shift.x += dRow[3*f    ];
						shift.y += dRow[3*f + 1];
						shift.z += dRow[3*f + 2];
					}
				}
			}
		}

		scratch_val_par[(size_t)th * data_pad] += local_val;

		if (!settings.constParticles)
		{
			// Disjoint per-particle ownership: write directly into gradDest with zero race
			gradDest[pos_block + 3*p    ] = pos_gx;
			gradDest[pos_block + 3*p + 1] = pos_gy;
			gradDest[pos_block + 3*p + 2] = pos_gz;

			if (hasMotion)
			{
				// In-place suffix sum: S[m] = sum_{f=m+1}^{fc-1} dC_dPos[f]
				for (int m = nm - 2; m >= 0; m--)
				{
					sRow[3*m    ] += sRow[3*(m + 1)    ];
					sRow[3*m + 1] += sRow[3*(m + 1) + 1];
					sRow[3*m + 2] += sRow[3*(m + 1) + 2];
				}
			}
		}
	}

	double cost = 0.0;

	for (int th = 0; th < num_threads; th++)
	{
		cost += scratch_val_par[(size_t)th * data_pad];
	}

	// Reduce only the tiny shared blocks (frame_block + def_block) across threads
	for (int th = 0; th < num_threads; th++)
	{
		const double* th_frame_grad = &scratch_shared_grad_par[(size_t)th * shared_stride];
		const double* th_def_grad   = th_frame_grad + frame_size;

		for (int i = 0; i < frame_size; i++)
		{
			gradDest[i] += th_frame_grad[i];
		}
		for (int i = 0; i < def_size; i++)
		{
			gradDest[def_block + i] += th_def_grad[i];
		}
	}

	if (hasMotion)
	{
		modular_alignment_detail::tryAccumulateAllDataTermGradients(
			motionModel, scratch_suffix_dC.data(), fc, &gradDest[mot_block],
			scratch_g_packed, num_threads, 0);
	}

	if (!settings.constParticles)
	{
		cost += motionModel.computePriorValueAndGradient(
			&x[mot_block], fc, &gradDest[mot_block]);
	}
	
	if (settings.deformationRegulariser > 0.0)
	{
		if (settings.perFrame2DDeformation)
		{
			for (int f = 0; f < fc; f++)
			{
				const int def_block_f = def_block + f * dc;
				
				cost += deformationModel2D.computePriorValueAndGradient(
					settings.deformationRegulariser,
					&x[def_block_f],
					&gradDest[def_block_f]);
			}
		}
		else
		{
			cost += deformationModel2D.computePriorValueAndGradient(
				settings.deformationRegulariser,
				&x[def_block],
				&gradDest[def_block]);
		}
	}

	if (optMode == 2)
	{
		relion_tomo::checkPendingSelfCheckError();

		std::vector<double> refGrad(xs, 0.0);
		const double refCost = gradAndValueStock(x, refGrad, P, P_phi, P_theta, P_psi);
		relion_tomo::checkPendingSelfCheckError();

		const double costDiff = std::abs(cost - refCost);
		const double costTol = 1e-11 * std::max(1.0, std::abs(refCost));
		if (!std::isfinite(cost) || !std::isfinite(refCost) || !(costDiff <= costTol))
		{
			REPORT_ERROR_STR("ModularAlignment::gradAndValue live self-check cost mismatch: diff="
				<< costDiff << ", cost=" << cost << ", refCost=" << refCost);
		}

		double maxGradDiff = 0.0;
		double maxGradRef = 0.0;
		for (int i = 0; i < xs; i++)
		{
			if (!std::isfinite(gradDest[i]) || !std::isfinite(refGrad[i]))
			{
				REPORT_ERROR_STR("ModularAlignment::gradAndValue live self-check non-finite grad at idx=" << i);
			}
			const double ad = std::abs(gradDest[i] - refGrad[i]);
			const double ar = std::abs(refGrad[i]);
			if (ad > maxGradDiff) maxGradDiff = ad;
			if (ar > maxGradRef) maxGradRef = ar;
		}
		// At L-BFGS convergence the true gradient approaches zero via cancellation of
		// O(|refCost|) particle/frame terms, so include an O(1e-14 * |refCost|) FP64 floor.
		const double gradTol = 1e-11 * std::max(1.0, maxGradRef) + 1e-14 * std::abs(refCost);
		if (!(maxGradDiff <= gradTol))
		{
			REPORT_ERROR_STR("ModularAlignment::gradAndValue live self-check grad mismatch: maxDiff="
				<< maxGradDiff << ", maxRef=" << maxGradRef);
		}
	}

	return cost;
}

template<class MotionModel, class DeformationModel2D>
void ModularAlignment<MotionModel, DeformationModel2D>::printDebuggingInfo(const std::vector<double> &x) const
{
	const int fs = getFrameStride();
	const int xs = x.size();
	const int pos_block = getPositionsBlockOffset(fs);
	const int mot_block = getMotionBlockOffset(fs);
	const int def_block = get2DDeformationsBlockOffset(fs);

	for (int i = 0; i < xs; i++)
	{
		if (!(x[i] == x[i])) // reject NaNs
		{
			return;
		}
	}

	std::vector<gravis::d4Matrix> P(fc), P_phi(fc), P_theta(fc), P_psi(fc);

	for (int f = 0; f < fc; f++)
	{
		double phi, theta, psi, dx, dy;

		readViewParams(x, f, phi, theta, psi, dx, dy);

		const gravis::d4Matrix Q =
				TaitBryan::anglesToMatrix4(phi, theta, psi);

		gravis::t4Vector<gravis::d3Matrix> dQ =
				TaitBryan::anglesToMatrixAndDerivatives(phi, theta, psi);

		gravis::d4Matrix Q_phi(dQ[0]);
		gravis::d4Matrix Q_theta(dQ[1]);
		gravis::d4Matrix Q_psi(dQ[2]);

		Q_phi(3,3) = 0.0;
		Q_theta(3,3) = 0.0;
		Q_psi(3,3) = 0.0;

		const gravis::d4Matrix centProj = minusCentre * frameProj[f];

		P[f] = plusCentre * Q * centProj;

		P_phi[f]   = plusCentre * Q_phi   * centProj;
		P_theta[f] = plusCentre * Q_theta * centProj;
		P_psi[f]   = plusCentre * Q_psi   * centProj;

		P[f](0,3) += dx;
		P[f](1,3) += dy;
	}

	for (int p = 0; p < 1; p++)
	{
		std::cout << "particle " << p << ":\n";

		gravis::d3Vector shift = settings.constParticles?
			gravis::d3Vector(0.0, 0.0, 0.0) :
			gravis::d3Vector(x[pos_block + 3*p], x[pos_block + 3*p+1], x[pos_block + 3*p+2]);

		for (int f = 0; f < 4; f++)
		{
			const gravis::d4Vector pos4(initialPos[p] + shift);

			//const gravis::d2Vector p0 = (frameProj[f] * gravis::d4Vector(initialPos[p])).xy();
			const gravis::d2Vector p0 = original2DPos[p*fc + f];
			const gravis::d2Vector pl = (P[f] * pos4).xy();

			const int def_block_f = def_block + (settings.perFrame2DDeformation? f * dc : 0);

			gravis::d2Vector def, def_x, def_y;
			deformationModel2D.computeShiftAndGradient(pl, &x[def_block_f], def, def_x, def_y);

			const gravis::d2Vector p1 = pl + def;

			std::cout << f << ": " << p0 << " vs. \n"
					  << pos4.xyz() << " -> " << pl << " -> " << p1 << " (" << def << ")\n"
					  << " (" << P[f] << ")\n";

			if (!settings.constParticles && f < fc-1)
			{
				motionModel.updatePosition(&x[mot_block + f*mpc], p, shift);
			}
		}

		std::cout << '\n';
	}
}

template<class MotionModel, class DeformationModel2D>
std::vector<gravis::d4Matrix> ModularAlignment<MotionModel, DeformationModel2D>::getProjections(
		const std::vector<double> &x,
		const std::vector<int>& frameSequence) const
{
	std::vector<gravis::d4Matrix> out(fc);
		
	for (int f = 0; f < fc; f++)
	{	
		double phi, theta, psi, dx, dy;
		readViewParams(x, f, phi, theta, psi, dx, dy);
		
		const gravis::d4Matrix Q = TaitBryan::anglesToMatrix4(phi, theta, psi);		
		
		const int fa = frameSequence[f];
		
		out[fa] = plusCentre * Q * minusCentre * frameProj[f];
		
		out[fa](0,3) += dx;
		out[fa](1,3) += dy;
	}
		
	return out;
}

template<class MotionModel, class DeformationModel2D>
std::vector<gravis::d3Vector> ModularAlignment<MotionModel, DeformationModel2D>::getParticlePositions(
		const std::vector<double>& x) const
{
	if (settings.constParticles)
	{
		return initialPos;
	}
	else
	{
		std::vector<gravis::d3Vector> out(pc);

		const int fs = getFrameStride();
		const int pos_block = getPositionsBlockOffset(fs);

		for (int p = 0; p < pc; p++)
		{
			out[p] = initialPos[p] + gravis::d3Vector(
					x[pos_block + 3*p    ],
					x[pos_block + 3*p + 1],
					x[pos_block + 3*p + 2]);
		}

		return out;
	}

}

template<class MotionModel, class DeformationModel2D>
Trajectory ModularAlignment<MotionModel, DeformationModel2D>::getTrajectory(
		const std::vector<double> &x, int p,
		const std::vector<int>& frameSequence) const
{
	Trajectory out(fc);
	
	if (settings.constParticles) return out;
	
	const int fs = getFrameStride();
	const int mot_block = getMotionBlockOffset(fs);

	gravis::d3Vector shift(0.0, 0.0, 0.0);
	
	for (int f = 0; f < fc; f++)
	{
		const int fa = frameSequence[f];
		
		out.shifts_Ang[fa] = pixelSize * shift;
		
		if (f < fc-1)
		{
			motionModel.updatePosition(&x[mot_block + f*mpc], p, shift);
		}
	}
	
	return out;
}

template<class MotionModel, class DeformationModel2D>
std::vector<Trajectory> ModularAlignment<MotionModel, DeformationModel2D>::exportTrajectories(
		const std::vector<double>& x,
		const std::vector<int>& frameSequence) const
{
	std::vector<Trajectory> out(pc);

	for (int p = 0; p < pc; p++)
	{
		out[p] = getTrajectory(x, p, frameSequence);
	}

	return out;
}

template<class MotionModel, class DeformationModel2D>
void ModularAlignment<MotionModel, DeformationModel2D>::visualiseTrajectories(
		const std::vector<double> &x, 
		double scale, 
		const std::string& tomo_name, 
		const std::string& file_name_root) const
{
	std::vector<int> timeSeq(fc);

	for (int f = 0; f < fc; f++)
	{
		timeSeq[f] = f;
	}

	std::vector<std::string> plot_names {"XY", "XZ", "YZ"};
	std::vector<gravis::i2Vector> dim_indices{
		gravis::i2Vector(0,1), 
		gravis::i2Vector(0,2), 
		gravis::i2Vector(1,2)};

	for (int dim = 0; dim < 3; dim++)
	{
		CPlot2D plot2D(tomo_name + ": Motion " + plot_names[dim]);
		plot2D.SetXAxisSize(600);
		plot2D.SetYAxisSize(600);
		plot2D.SetDrawLegend(false);
		plot2D.SetFlipY(true);

		for (int p = 0; p < pc; p++)
		{
			Trajectory track = getTrajectory(x, p, timeSeq);

			// Mark start of each track
			CDataSet start;
			start.SetDrawMarker(true);
			start.SetMarkerSize(8);
			start.SetDatasetColor(0.2,0.5,1.0);

			const gravis::d3Vector a = initialPos[p] + scale * track.shifts_Ang[0] / pixelSize;
			const gravis::i2Vector di = dim_indices[dim];

			CDataPoint point3(a[di[0]],a[di[1]]);
			start.AddDataPoint(point3);
			plot2D.AddDataSet(start);
		}

		for (int p = 0; p < pc; p++)
		{
			Trajectory track = getTrajectory(x, p, timeSeq);

			CDataSet curve;
			curve.SetDrawMarker(false);
			curve.SetDatasetColor(0.0,0.0,0.0);
			curve.SetLineWidth(0.5);

			for (int f = 0; f < fc; f++)
			{
				const gravis::d3Vector a = initialPos[p] + scale * track.shifts_Ang[f] / pixelSize;
				const gravis::i2Vector di = dim_indices[dim];

				CDataPoint point(a[di[0]],a[di[1]]);

				curve.AddDataPoint(point);
			}

			plot2D.AddDataSet(curve);
		}

		for (int p = 0; p < pc; p++)
		{
			Trajectory track = getTrajectory(x, p, timeSeq);

			CDataSet dots;
			dots.SetDrawMarker(true);
			dots.SetDrawLine(false);
			dots.SetMarkerSize(2);
			dots.SetDatasetColor(0.5,0.5,0.5);

			for (int f = 0; f < fc; f++)
			{
				const gravis::d3Vector a = initialPos[p] + scale * track.shifts_Ang[f] / pixelSize;
				const gravis::i2Vector di = dim_indices[dim];

				CDataPoint point(a[di[0]],a[di[1]]);

				dots.AddDataPoint(point);
			}

			plot2D.AddDataSet(dots);
		}

		std::string label_x = plot_names[dim].substr(0,1) +
				" (in pixels; trajectory scaled by " + ZIO::itoa(scale) + ")";

		std::string label_y = plot_names[dim].substr(1,1);

		plot2D.SetXAxisTitle(label_x);
		plot2D.SetYAxisTitle(label_y);

		FileName fn_eps = file_name_root + "_" + plot_names[dim] + ".eps";

		plot2D.OutputPostScriptPlot(fn_eps);
	}
}

template<class MotionModel, class DeformationModel2D>
std::vector<std::vector<double> > ModularAlignment<MotionModel, DeformationModel2D>::get2DDeformations(
		const std::vector<double>& x, 
		const std::vector<int>& frameSequence) const
{
	if (deformationModel2D.getParameterCount() == 0)
	{
		return std::vector<std::vector<double>>(0);
	}
	
	const int fs = getFrameStride();
	const int def_off = get2DDeformationsBlockOffset(fs);
	
	std::vector<std::vector<double>> out(fc);
	
	int dcs = settings.perFrame2DDeformation? 1 : 0;
	
	out.resize(fc);
	
	for (int f = 0; f < fc; f++)
	{
		const int ff = frameSequence[f];
		
		out[ff].resize(dc);
		
		for (int i = 0; i < dc; i++)
		{
			out[ff][i] = x[def_off + f*dcs*dc + i];
		}
	}

	return out;
}

template<class MotionModel, class DeformationModel2D>
void ModularAlignment<MotionModel, DeformationModel2D>::visualise2DDeformations(
		const std::vector<double>& x, 
		const gravis::i2Vector& imageSize,
		const gravis::i2Vector& gridSize,
		const std::string& tomo_name, 
		const std::string& file_name_root) const
{
	if (deformationModel2D.getParameterCount() == 0)
	{
		return;
	}
	
	const int fs = getFrameStride();
	const int def_block = get2DDeformationsBlockOffset(fs);
	
	const int subdiv = 5;
	const int substeps = 200;
	const double delta_scale = 8.0;
	
	const gravis::d2Vector gridSpacing(
		imageSize.x / (double) (gridSize.x - 1),
		imageSize.y / (double) (gridSize.y - 1) );
	
	const int efc = settings.perFrame2DDeformation? fc : 1;
	
	for (int f = 0; f < efc; f++)
	{
		const int def_block_f = def_block + (settings.perFrame2DDeformation? f * dc : 0);
		
		CPlot2D plot2D(tomo_name + ": 2D-Deformation (scaled up by a factor of "+ZIO::itoa((int)delta_scale)+")");
		plot2D.SetXAxisSize(600);
		plot2D.SetYAxisSize(600);
		plot2D.SetDrawLegend(false);
		plot2D.SetFlipY(true);
		plot2D.SetDrawXAxisGridLines(false);
		plot2D.SetDrawYAxisGridLines(false);
		
		CDataSet original_main;
		original_main.SetDrawMarker(false);
		original_main.SetDatasetColor(0.6,0.6,1.0);
		original_main.SetLineWidth(0.5);
		
		CDataSet original_aux;
		original_aux.SetDrawMarker(false);
		original_aux.SetDatasetColor(0.8,0.8,1.0);
		original_aux.SetLineWidth(0.25);
		
		CDataSet warped_main;
		warped_main.SetDrawMarker(false);
		warped_main.SetDatasetColor(0.0,0.0,0.0);
		warped_main.SetLineWidth(0.5);
		
		CDataSet warped_aux;
		warped_aux.SetDrawMarker(false);
		warped_aux.SetDatasetColor(0.4,0.4,0.4);
		warped_aux.SetLineWidth(0.25);
		
		std::vector<CDataSet> 
			original_main_lines,
			original_aux_lines,
			warped_main_lines,
			warped_aux_lines;
		
		std::vector<int> lines_per_dim{
			(gridSize.x - 1) * subdiv + 1,
			(gridSize.y - 1) * subdiv + 1};
		
		for (int dim = 0; dim < 2; dim++)
		for (int i = 0; i < lines_per_dim[dim]; i++)
		{
			CDataSet data_original, data_warped;
			std::vector<CDataSet>* target_original;
			std::vector<CDataSet>* target_warped;
			
			if (i % subdiv == 0)
			{
				data_original = original_main;
				data_warped = warped_main;
				target_original = &original_main_lines;
				target_warped = &warped_main_lines;
			}
			else
			{
				data_original = original_aux;
				data_warped = warped_aux;
				target_original = &original_aux_lines;
				target_warped = &warped_aux_lines;
			}
			
			gravis::d2Vector p0, p1;
			
			if (dim == 0)
			{
				const double gx = (i / (double) subdiv) * gridSpacing.x;
				
				p0 = gravis::d2Vector(gx, 0);
				p1 = gravis::d2Vector(gx, imageSize.y);
			}
			else
			{
				const double gy = (i / (double) subdiv) * gridSpacing.y;
				
				p0 = gravis::d2Vector(0, gy);
				p1 = gravis::d2Vector(imageSize.x, gy);
			}
			
			data_original.AddDataPoint(CDataPoint(p0.x, p0.y));
			data_original.AddDataPoint(CDataPoint(p1.x, p1.y));
			
			(*target_original).push_back(data_original);
			
			
			const gravis::d2Vector d = p1 - p0;
			
			std::vector<gravis::d2Vector> points(substeps+1);
			
			for (int j = 0; j < substeps+1; j++)
			{
				const gravis::d2Vector pl = p0 + (j / (double)substeps) * d;
				
				gravis::d2Vector def, def_x, def_y;
				
				deformationModel2D.computeShiftAndGradient(pl, &x[def_block_f], def, def_x, def_y);
				
				points[j] = pl + delta_scale * def;
			}
			
			for (int j = 0; j < substeps; j++)
			{
				const gravis::d2Vector q0 = points[j];
				const gravis::d2Vector q1 = points[j+1];
				
				data_warped.AddDataPoint(CDataPoint(q0.x, q0.y));
				data_warped.AddDataPoint(CDataPoint(q1.x, q1.y));
			}
			
			(*target_warped).push_back(data_warped);
		}
		
		
		for (int i = 0; i < original_aux_lines.size(); i++)
		{
			plot2D.AddDataSet(original_aux_lines[i]);
		}
		
		for (int i = 0; i < original_main_lines.size(); i++)
		{
			plot2D.AddDataSet(original_main_lines[i]);
		}
		
		for (int i = 0; i < warped_aux_lines.size(); i++)
		{
			plot2D.AddDataSet(warped_aux_lines[i]);
		}
		
		for (int i = 0; i < warped_main_lines.size(); i++)
		{
			plot2D.AddDataSet(warped_main_lines[i]);
		}
		
		std::string fn_eps = file_name_root;
		
		if (settings.perFrame2DDeformation)
		{
			fn_eps += "_frame_" + ZIO::itoa(f) + ".eps";
		}
		else
		{
			fn_eps += ".eps";
		}
		
		plot2D.OutputPostScriptPlot(FileName(fn_eps));
	}
}

template<class MotionModel, class DeformationModel2D>
void ModularAlignment<MotionModel, DeformationModel2D>::visualiseShifts(
		const std::vector<double> &x,
		const std::string &tomo_name,
		const std::string &file_name_root) const
{
	const int fs = getFrameStride();
	const int xs = x.size();
	const int pos_block = getPositionsBlockOffset(fs);
	const int mot_block = getMotionBlockOffset(fs);
	const int def_block = get2DDeformationsBlockOffset(fs);

	for (int i = 0; i < xs; i++)
	{
		if (!(x[i] == x[i])) // reject NaNs
		{
			return;
		}
	}

	std::vector<gravis::d4Matrix> P(fc);

	for (int f = 0; f < fc; f++)
	{
		double phi, theta, psi, dx, dy;

		readViewParams(x, f, phi, theta, psi, dx, dy);

		const gravis::d4Matrix Q =
				TaitBryan::anglesToMatrix4(phi, theta, psi);

		const gravis::d4Matrix centProj = minusCentre * frameProj[f];

		P[f] = plusCentre * Q * centProj;

		P[f](0,3) += dx;
		P[f](1,3) += dy;
	}


	const double diam = CCs[0].xdim - 8;
	const double m = maxRange * paddingFactor;

	CPlot2D plot2D(tomo_name + ": 2D position changes");
	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(600);
	plot2D.SetDrawLegend(false);
	plot2D.SetFlipY(true);
	plot2D.SetDrawXAxisGridLines(false);
	plot2D.SetDrawYAxisGridLines(false);

	{
		CDataSet boundary;
		boundary.SetDrawMarker(false);
		boundary.SetDatasetColor(0.5,0.5,0.5);
		boundary.SetLineWidth(1);

		boundary.AddDataPoint(CDataPoint(-m,       -m));
		boundary.AddDataPoint(CDataPoint(diam - m, -m));
		boundary.AddDataPoint(CDataPoint(diam - m, diam - m));
		boundary.AddDataPoint(CDataPoint(-m,       diam - m));
		boundary.AddDataPoint(CDataPoint(-m,       -m));

		plot2D.AddDataSet(boundary);
	}

	for (int dim = 0; dim < 2; dim++)
	{
		CDataSet crosshair;
		crosshair.SetDrawMarker(false);
		crosshair.SetDatasetColor(0.5,0.5,0.5);
		crosshair.SetLineWidth(0.25);

		gravis::d2Vector m0(0.0, 0.0);
		gravis::d2Vector m1(diam, diam);

		m0[dim] = m1[dim] = maxRange * paddingFactor;

		crosshair.AddDataPoint(CDataPoint(m0.x - m, m0.y - m));
		crosshair.AddDataPoint(CDataPoint(m1.x - m, m1.y - m));

		plot2D.AddDataSet(crosshair);
	}


	std::vector<CDataSet> points_by_frame(fc);

	for (int f = 0; f < fc; f++)
	{
		gravis::dRGB c = ColorHelper::signedToRedBlue(f/(double)fc);

		points_by_frame[f].SetDrawMarker(true);
		points_by_frame[f].SetDrawLine(false);
		points_by_frame[f].SetDatasetColor(c.r,c.g,c.b);
		points_by_frame[f].SetMarkerSize(3);
	}

	for (int p = 0; p < pc; p++)
	{
		gravis::d3Vector shift = settings.constParticles?
			gravis::d3Vector(0.0, 0.0, 0.0) :
			gravis::d3Vector(x[pos_block + 3*p], x[pos_block + 3*p+1], x[pos_block + 3*p+2]);

		for (int f = 0; f < fc; f++)
		{
			const gravis::d4Vector pos4(initialPos[p] + shift);

			//const gravis::d2Vector p0 = (frameProj[f] * gravis::d4Vector(initialPos[p])).xy();
			const gravis::d2Vector p0 = original2DPos[p*fc + f];
			const gravis::d2Vector pl = (P[f] * pos4).xy();

			const int def_block_f = def_block + (settings.perFrame2DDeformation? f * dc : 0);

			gravis::d2Vector def, def_x, def_y;
			deformationModel2D.computeShiftAndGradient(pl, &x[def_block_f], def, def_x, def_y);

			const gravis::d2Vector p1 = pl + def;

			const gravis::d2Vector dp = p1 - p0;

			points_by_frame[f].AddDataPoint(CDataPoint(dp.x,dp.y));

			if (!settings.constParticles)
			{
				if (f < fc-1)
				{
					motionModel.updatePosition(&x[mot_block + f*mpc], p, shift);
				}
			}
		}
	}

	for (int f = fc-1; f >= 0; f--)
	{
		plot2D.AddDataSet(points_by_frame[f]);
	}

	FileName fn_eps = file_name_root + ".eps";

	plot2D.OutputPostScriptPlot(fn_eps);
}

template<class MotionModel, class DeformationModel2D>
void ModularAlignment<MotionModel, DeformationModel2D>::report(
		int iteration, double cost, const std::vector<double> &x) const
{
	if (devMode)
	{
		int prec = (int)(log(iteration) / log(10));
		int step = pow(10, prec);

		if (prec == 0 || iteration % step == 0)
		{
			std::cout << iteration << " \t " << std::setw(11) << std::setprecision(10) << cost << std::endl;
		}
	}
	else
	{
		Log::updateProgress(progressBarOffset + iteration);
	}

	lastIterationNumber = iteration;
}

template<class MotionModel, class DeformationModel2D>
void ModularAlignment<MotionModel, DeformationModel2D>::printParameters(const std::vector<double> &x, std::ofstream &stream)
{
	const int fs = getFrameStride();

	for (int f = 1; f < fc; f++)
	{
		int offset = (f-1)*fs;

		if (!settings.constAngles)
		{
			stream << '[' << x[offset] << ", " << x[offset+1] << ", " << x[offset+2] << "] ";

			offset += 3;
		}

		if (!settings.constShifts)
		{
			stream << '[' << x[offset] << ", " << x[offset+1] << "] ";

			offset += 2;
		}
		stream << '\n';
	}
}



template<class MotionModel, class DeformationModel2D>
inline void ModularAlignment<MotionModel, DeformationModel2D>::readViewParams(
		const std::vector<double>& x, int f,
		double& phi, double& theta, double& psi,
		double& dx, double& dy) const
{
	const int fs = getFrameStride();

	#if ALIGN_FIRST_FRAME

	int offset = f * fs;

	#else

	if (f == 0)
	{
		phi = 0.0;
		theta = 0.0;
		psi = 0.0;
		dx = 0.0;
		dy = 0.0;

		return;
	}

	int offset = (f-1) * fs;

	#endif

	
	if (settings.constAngles)
	{
		phi   = 0.0;
		theta = 0.0;
		psi   = 0.0;
	}
	else
	{
		phi   = ANGLE_SCALE * x[offset  ];
		theta = ANGLE_SCALE * x[offset+1];
		psi   = ANGLE_SCALE * x[offset+2];

		offset += 3;
	}

	if (settings.constShifts)
	{
		dx    = 0.0;
		dy    = 0.0;
	}
	else
	{
		dx    = x[offset  ];
		dy    = x[offset+1];

		offset += 2;
	}
}





#endif
