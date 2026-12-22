#ifndef GP_MOTION_MODEL_H
#define GP_MOTION_MODEL_H

#include <src/jaz/gravis/t3Vector.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <src/error.h>
#include <src/Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>
#include <omp.h>

class Tomogram;

class GPMotionModel
{
	public:
		
			struct Parameters
			{
				double sig_vel, sig_div;
				bool params_scaled_by_dose, sqExpKernel;
				int maxEDs;
			};

			
		GPMotionModel(
				const ParticleSet& dataSet,
				const std::vector<ParticleIndex>& partIndices,
				const Tomogram& tomogram,
				Parameters parameters,
				bool verbose);

		
			std::vector<gravis::d3Vector> initialPos;
			std::vector<double> deformationBasis, deformationLambda;
			int pc, bc;


		inline void updatePosition(
				const double* x,
				int particle_index,
				gravis::d3Vector& position) const;

		inline void updateDataTermGradient(
				const gravis::d3Vector *dC_dPos,
				int particle_index,
				int fc,
				double *target) const;

		inline void computeAllPositions(
				const double* x_mot,
				int fc,
				double* deltaOut,
				std::vector<double>& xPackedScratch,
				int num_threads) const;

		inline void accumulateAllDataTermGradients(
				const double* suffixAll,
				int fc,
				double* target,
				std::vector<double>& gPackedScratch,
				int num_threads) const;

		inline double computePriorValueAndGradient(
				const double *x,
				int fc,
				double* gradDest) const;

		inline int getParameterCount() const;


};

inline void GPMotionModel::updatePosition(
    const double* x,
	int particle_index,
	gravis::d3Vector& position) const
{
	gravis::d3Vector d(0.0, 0.0, 0.0);

	for (int b = 0; b < bc; b++)
	{
		const double def = deformationBasis[particle_index*bc + b];
		
		d.x += x[3*b    ] * def;
		d.y += x[3*b + 1] * def;
		d.z += x[3*b + 2] * def;
	}

	position += d;
}

inline void GPMotionModel::updateDataTermGradient(
	const gravis::d3Vector* dC_dPos,
	int particle_index,
	int fc,
	double* target) const
{
	if (fc <= 1 || bc <= 0) return;

	const int optMode = relion_tomo::cpuOptMode();

	if (optMode == 0)
	{
		for (int m = 0; m < fc - 1; m++)
		{
			for (int b = 0; b < bc; b++)
			{
				gravis::d3Vector dC_dXm(0.0, 0.0, 0.0);
				const double def = deformationBasis[particle_index*bc + b];

				for (int f = m+1; f < fc; f++)
				{
					dC_dXm += def * dC_dPos[f];
				}

				const int i0 = 3*(m*bc + b);

				target[i0    ] += dC_dXm.x;
				target[i0 + 1] += dC_dXm.y;
				target[i0 + 2] += dC_dXm.z;
			}
		}
		return;
	}

	const int nm = fc - 1;
	std::vector<gravis::d3Vector> suffix(nm);
	gravis::d3Vector acc(0.0, 0.0, 0.0);

	for (int m = nm - 1; m >= 0; m--)
	{
		acc += dC_dPos[m + 1];
		suffix[m] = acc;
	}

	const double* defRow = &deformationBasis[particle_index * bc];

	if (optMode == 2 && !omp_in_parallel())
	{
		std::vector<double> optDelta(3 * nm * bc, 0.0);
		std::vector<double> refDelta(3 * nm * bc, 0.0);

		for (int m = 0; m < nm; m++)
		{
			const double sx = suffix[m].x;
			const double sy = suffix[m].y;
			const double sz = suffix[m].z;
			double* dst = optDelta.data() + 3 * m * bc;

			for (int b = 0; b < bc; b++)
			{
				const double def = defRow[b];
				dst[3*b    ] = def * sx;
				dst[3*b + 1] = def * sy;
				dst[3*b + 2] = def * sz;
			}
		}

		for (int m = 0; m < nm; m++)
		{
			for (int b = 0; b < bc; b++)
			{
				gravis::d3Vector dC_dXm(0.0, 0.0, 0.0);
				const double def = defRow[b];

				for (int f = m + 1; f < fc; f++)
				{
					dC_dXm += def * dC_dPos[f];
				}

				const int i0 = 3 * (m * bc + b);
				refDelta[i0    ] = dC_dXm.x;
				refDelta[i0 + 1] = dC_dXm.y;
				refDelta[i0 + 2] = dC_dXm.z;
			}
		}

		double maxDiff = 0.0;
		for (size_t i = 0; i < optDelta.size(); i++)
		{
			const double diff = std::abs(optDelta[i] - refDelta[i]);
			const double tol = 1e-11 * std::max(1.0, std::abs(refDelta[i]));
			if (!std::isfinite(optDelta[i]) || !std::isfinite(refDelta[i]) || !(diff <= tol))
			{
				REPORT_ERROR_STR("GPMotionModel::updateDataTermGradient live self-check failed: diff=" << diff << ", tol=" << tol);
			}
			if (diff > maxDiff) maxDiff = diff;
		}

		for (size_t i = 0; i < optDelta.size(); i++)
		{
			target[i] += optDelta[i];
		}
		return;
	}

	for (int m = 0; m < nm; m++)
	{
		const double sx = suffix[m].x;
		const double sy = suffix[m].y;
		const double sz = suffix[m].z;
		double* dst = target + 3 * m * bc;

		for (int b = 0; b < bc; b++)
		{
			const double def = defRow[b];
			dst[3*b    ] += def * sx;
			dst[3*b + 1] += def * sy;
			dst[3*b + 2] += def * sz;
		}
	}
}

inline void GPMotionModel::computeAllPositions(
	const double* x_mot,
	int fc,
	double* deltaOut,
	std::vector<double>& xPackedScratch,
	int num_threads) const
{
	if (pc <= 0 || bc <= 0 || fc <= 1) return;

	using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

	const int nm = fc - 1;
	const int cols = 3 * nm;
	const size_t xSize = (size_t)bc * (size_t)cols;

	if (xPackedScratch.size() < xSize)
	{
		xPackedScratch.resize(xSize);
	}

	for (int m = 0; m < nm; m++)
	{
		const double* srcM = x_mot + 3 * m * bc;
		for (int b = 0; b < bc; b++)
		{
			double* dst = xPackedScratch.data() + (size_t)b * cols + 3 * m;
			dst[0] = srcM[3*b    ];
			dst[1] = srcM[3*b + 1];
			dst[2] = srcM[3*b + 2];
		}
	}

	Eigen::Map<const RowMat> B(deformationBasis.data(), pc, bc);
	Eigen::Map<const RowMat> X(xPackedScratch.data(), bc, cols);
	Eigen::Map<RowMat> D(deltaOut, pc, cols);

	const int nthr = std::max(1, std::min(num_threads, pc));
	#pragma omp parallel num_threads(nthr) if(nthr > 1)
	{
		const int tid = omp_get_thread_num();
		const int nth = omp_get_num_threads();
		const int p0 = (pc * tid) / nth;
		const int p1 = (pc * (tid + 1)) / nth;
		if (p1 > p0)
		{
			D.middleRows(p0, p1 - p0).noalias() = B.middleRows(p0, p1 - p0) * X;
		}
	}
}

inline void GPMotionModel::accumulateAllDataTermGradients(
	const double* suffixAll,
	int fc,
	double* target,
	std::vector<double>& gPackedScratch,
	int num_threads) const
{
	if (pc <= 0 || bc <= 0 || fc <= 1) return;

	using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

	const int nm = fc - 1;
	const int cols = 3 * nm;
	const size_t gSize = (size_t)bc * (size_t)cols;

	if (gPackedScratch.size() < gSize)
	{
		gPackedScratch.resize(gSize);
	}

	Eigen::Map<const RowMat> B(deformationBasis.data(), pc, bc);
	Eigen::Map<const RowMat> S(suffixAll, pc, cols);
	Eigen::Map<RowMat> G(gPackedScratch.data(), bc, cols);

	const int nthr = std::max(1, std::min(num_threads, bc));
	#pragma omp parallel num_threads(nthr) if(nthr > 1)
	{
		const int tid = omp_get_thread_num();
		const int nth = omp_get_num_threads();
		const int b0 = (bc * tid) / nth;
		const int b1 = (bc * (tid + 1)) / nth;
		if (b1 > b0)
		{
			G.middleRows(b0, b1 - b0).noalias() = B.middleCols(b0, b1 - b0).transpose() * S;
		}
	}

	for (int m = 0; m < nm; m++)
	{
		double* dstM = target + 3 * m * bc;
		for (int b = 0; b < bc; b++)
		{
			const double* src = gPackedScratch.data() + (size_t)b * cols + 3 * m;
			dstM[3*b    ] += src[0];
			dstM[3*b + 1] += src[1];
			dstM[3*b + 2] += src[2];
		}
	}
}

inline double GPMotionModel::computePriorValueAndGradient(
	const double* x,
	int fc,
	double* gradDest) const
{
	double cost = 0.0;
	
	for (int m = 0; m < fc-1; m++)
	{
		for (int b = 0; b < bc; b++)
		{
			const int i0 = 3*(m*bc + b);
			
			gradDest[i0  ] += 2.0 * x[i0  ];
			gradDest[i0+1] += 2.0 * x[i0+1];
			gradDest[i0+2] += 2.0 * x[i0+2];
			
			cost += x[i0]*x[i0] + x[i0+1]*x[i0+1] + x[i0+2]*x[i0+2];
		}
	}
	
	return cost;
}

inline int GPMotionModel::getParameterCount() const
{
	return 3 * bc;
}

#endif
