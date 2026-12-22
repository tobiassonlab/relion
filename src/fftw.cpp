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
/***************************************************************************
 *
 * Authors:    Roberto Marabini					(roberto@cnb.csic.es)
 *			   Carlos Oscar S. Sorzano			(coss@cnb.csic.es)
 *
 * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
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
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
 * 02111-1307  USA
 *
 *	All comments concerning this program package may be sent to the
 *	e-mail address 'xmipp@cnb.csic.es'
 ***************************************************************************/

#include "src/macros.h"
#include "src/fftw.h"
#include "src/args.h"
#include <algorithm>
#include <cstring>
#include <mutex>
#include <string.h>
#include <math.h>
#include <sys/resource.h>
#ifdef _OPENMP
#include <omp.h>
#endif

//#define TIMING_FFTW
#ifdef TIMING_FFTW
	#define RCTIC(label) (timer_fftw.tic(label))
	#define RCTOC(label) (timer_fftw.toc(label))

	Timer timer_fftw;
	int TIMING_FFTW_PLAN = timer_fftw.setNew("fftw - plan");
	int TIMING_FFTW_EXECUTE = timer_fftw.setNew("fftw - exec");
	int TIMING_FFTW_NORMALISE = timer_fftw.setNew("fftw - normalise");
	int TIMING_FFTW_COPY = timer_fftw.setNew("fftw - copy");
#else
	#define RCTIC(label)
	#define RCTOC(label)
#endif

//#define DEBUG_PLANS

// Constructors and destructors --------------------------------------------
FourierTransformer::FourierTransformer():
		plans_are_set(false), hasForwardPlan(false), hasBackwardPlan(false)
{
	init();

#ifdef DEBUG_PLANS
	std::cerr << "INIT this= "<<this<< std::endl;
#endif
}

FourierTransformer::~FourierTransformer()
{
	clear();
#ifdef DEBUG_PLANS
	std::cerr << "CLEARED this= "<<this<< std::endl;
#endif
}

FourierTransformer::FourierTransformer(const FourierTransformer& op) :
		plans_are_set(false), hasForwardPlan(false), hasBackwardPlan(false)
{
	init();
	// New object is an extact copy of op
	*this = op;
}

static std::atomic<int> g_fftw_plan_nthreads(1);

int FourierTransformer::getFftwPlanThreads()
{
	return g_fftw_plan_nthreads.load(std::memory_order_relaxed);
}

static inline int effectiveFftwPlanThreads()
{
#ifdef _OPENMP
	if (omp_in_parallel())
		return 1;
#endif
	return FourierTransformer::getFftwPlanThreads();
}

void FourierTransformer::setFftwPlanThreads(int nthreads)
{
	if (nthreads < 1) nthreads = 1;
	#pragma omp critical(FourierTransformer_fftw_plan)
	{
		g_fftw_plan_nthreads.store(nthreads, std::memory_order_relaxed);
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
#ifdef RELION_SINGLE_PRECISION
		fftwf_plan_with_nthreads(nthreads);
#else
		fftw_plan_with_nthreads(nthreads);
#endif
#endif
	}
}

void relionLiftNofileLimit()
{
	static std::once_flag nofile_once;
	std::call_once(nofile_once, []() {
		struct rlimit rl;
		if (::getrlimit(RLIMIT_NOFILE, &rl) != 0)
			return;
		const rlim_t target = (rl.rlim_max == RLIM_INFINITY || rl.rlim_max > 16384)
		                      ? static_cast<rlim_t>(16384)
		                      : rl.rlim_max;
		if (rl.rlim_cur < target)
		{
			struct rlimit next_rl = rl;
			next_rl.rlim_cur = target;
			(void)::setrlimit(RLIMIT_NOFILE, &next_rl);
		}
	});
}

void relionInitCpuThreading(int nr_threads)
{
	relionLiftNofileLimit();
	if (nr_threads < 1)
		nr_threads = 1;
#ifdef _OPENMP
	omp_set_num_threads(nr_threads);
#endif
#if defined(HAVE_FFTW_THREADS) && !defined(MKLFFT)
	static std::once_flag fftw_threads_init_once;
	static int fftw_init_ok = 1;
	static int fftwf_init_ok = 1;
	std::call_once(fftw_threads_init_once, []() {
		fftw_init_ok = fftw_init_threads();
		fftwf_init_ok = fftwf_init_threads();
	});
	if (fftw_init_ok == 0 || fftwf_init_ok == 0)
		REPORT_ERROR("Multithreaded FFTW failed to initialize");
#endif
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
	FourierTransformer::setFftwPlanThreads(nr_threads);
#endif
}

void FourierTransformer::init()
{
	fReal = NULL;
	fComplex = NULL;
	fPlanForward = NULL;
	fPlanBackward = NULL;
	dataPtr = NULL;
	complexDataPtr = NULL;
	plans_are_set = false;
	hasForwardPlan = false;
	hasBackwardPlan = false;
	planIsComplex = false;
	planNdim = 0;
	planInAlign = 0;
	planOutAlign = 0;
	planNthreads = 1;
	planZdim = 0;
	planYdim = 0;
	planXdim = 0;
}

void FourierTransformer::clear()
{
	fFourier.clear();
	// Clean-up all other FFTW-allocated memory
	destroyPlans();
	// Initialise all pointers to NULL
	init();

}

void FourierTransformer::cleanup()
{
	// First clear object and destroy plans
	clear();
	// Then clean up all the junk fftw keeps lying around
	// SOMEHOW THE FOLLOWING IS NOT ALLOWED WHEN USING MULTPLE TRANSFORMER OBJECTS....
#ifdef RELION_SINGLE_PRECISION
	fftwf_cleanup();
#else
	fftw_cleanup();
#endif

#ifdef DEBUG_PLANS
	std::cerr << "CLEANED-UP this= "<<this<< std::endl;
#endif

}

void FourierTransformer::destroyPlans()
{
	if (!hasForwardPlan && !hasBackwardPlan && !plans_are_set)
		return;
	// Anything to do with plans has to be protected for threads!
	#pragma omp critical(FourierTransformer_fftw_plan)
	{
		if (hasForwardPlan && fPlanForward != NULL)
		{
#ifdef RELION_SINGLE_PRECISION
			fftwf_destroy_plan(fPlanForward);
#else
			fftw_destroy_plan(fPlanForward);
#endif
			fPlanForward = NULL;
			hasForwardPlan = false;
		}
		if (hasBackwardPlan && fPlanBackward != NULL)
		{
#ifdef RELION_SINGLE_PRECISION
			fftwf_destroy_plan(fPlanBackward);
#else
			fftw_destroy_plan(fPlanBackward);
#endif
			fPlanBackward = NULL;
			hasBackwardPlan = false;
		}
		plans_are_set = false;
	}
}

// Initialization ----------------------------------------------------------
const MultidimArray<RFLOAT> &FourierTransformer::getReal() const
{
	return (*fReal);
}

const MultidimArray<Complex > &FourierTransformer::getComplex() const
{
	return (*fComplex);
}


void FourierTransformer::setReal(MultidimArray<RFLOAT> &input, bool force_new_plans)
{
	const long int zdim = ZSIZE(input);
	const long int ydim = YSIZE(input);
	const long int xdim = XSIZE(input);
	const long int fxdim = xdim / 2 + 1;

	fFourier.reshape(zdim, ydim, fxdim);
	fReal = &input;
	fComplex = NULL;

	RFLOAT* inPtr = MULTIDIM_ARRAY(input);
	Complex* outPtr = MULTIDIM_ARRAY(fFourier);

#ifdef RELION_SINGLE_PRECISION
	const int inAlign  = fftwf_alignment_of(inPtr);
	const int outAlign = fftwf_alignment_of((float*)outPtr);
#else
	const int inAlign  = fftw_alignment_of(inPtr);
	const int outAlign = fftw_alignment_of((double*)outPtr);
#endif
	const int curThreads = effectiveFftwPlanThreads();

	const bool canReuse = (!force_new_plans)
		&& (hasForwardPlan || hasBackwardPlan)
		&& (!planIsComplex)
		&& (planZdim == zdim)
		&& (planYdim == ydim)
		&& (planXdim == xdim)
		&& (planInAlign == inAlign)
		&& (planOutAlign == outAlign)
		&& (planNthreads == curThreads)
		&& ((void*)inPtr != (void*)outPtr);

	if (!canReuse)
	{
		destroyPlans();
		int ndim = 3;
		if (zdim == 1)
		{
			ndim = 2;
			if (ydim == 1)
				ndim = 1;
		}
		planIsComplex = false;
		planNdim = ndim;
		planZdim = zdim;
		planYdim = ydim;
		planXdim = xdim;
		planInAlign = inAlign;
		planOutAlign = outAlign;
		planNthreads = curThreads;
	}

	dataPtr = inPtr;
	complexDataPtr = outPtr;
}

void FourierTransformer::setReal(MultidimArray<Complex > &input, bool force_new_plans)
{
	const int curThreads = effectiveFftwPlanThreads();
	bool recomputePlan=false;
	if (fComplex==NULL)
		recomputePlan=true;
	else if (complexDataPtr!=MULTIDIM_ARRAY(input))
		recomputePlan=true;
	else if (!planIsComplex || planNthreads != curThreads)
		recomputePlan=true;
	else
		recomputePlan=!(fComplex->sameShape(input));

	fFourier.resize(input);
	fComplex=&input;
	fReal=NULL;
	dataPtr=NULL;

	if (recomputePlan || force_new_plans)
	{
		int ndim=3;
		if (ZSIZE(input)==1)
		{
			ndim=2;
			if (YSIZE(input)==1)
				ndim=1;
		}
		int *N = new int[ndim];
		switch (ndim)
		{
		case 1:
			N[0]=XSIZE(input);
			break;
		case 2:
			N[0]=YSIZE(input);
			N[1]=XSIZE(input);
			break;
		case 3:
			N[0]=ZSIZE(input);
			N[1]=YSIZE(input);
			N[2]=XSIZE(input);
			break;
		}

		// Destroy both forward and backward plans if they already exist
		destroyPlans();

		planIsComplex = true;
		planNdim = ndim;
		planZdim = ZSIZE(input);
		planYdim = YSIZE(input);
		planXdim = XSIZE(input);
		planNthreads = curThreads;

		RCTIC(TIMING_FFTW_PLAN);
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			const int savedThreads = g_fftw_plan_nthreads.load(std::memory_order_relaxed);
			planNthreads = effectiveFftwPlanThreads();
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			if (savedThreads != planNthreads)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(planNthreads);
#else
				fftw_plan_with_nthreads(planNthreads);
#endif
			}
#endif
#ifdef RELION_SINGLE_PRECISION
			fPlanForward = fftwf_plan_dft(ndim, N, (fftwf_complex*) MULTIDIM_ARRAY(*fComplex),
						      (fftwf_complex*) MULTIDIM_ARRAY(fFourier), FFTW_FORWARD, FFTW_ESTIMATE);
			fPlanBackward = fftwf_plan_dft(ndim, N, (fftwf_complex*) MULTIDIM_ARRAY(fFourier),
						       (fftwf_complex*) MULTIDIM_ARRAY(*fComplex), FFTW_BACKWARD, FFTW_ESTIMATE);
#else
			fPlanForward = fftw_plan_dft(ndim, N, (fftw_complex*) MULTIDIM_ARRAY(*fComplex),
						     (fftw_complex*) MULTIDIM_ARRAY(fFourier), FFTW_FORWARD, FFTW_ESTIMATE);
			fPlanBackward = fftw_plan_dft(ndim, N, (fftw_complex*) MULTIDIM_ARRAY(fFourier),
						      (fftw_complex*) MULTIDIM_ARRAY(*fComplex), FFTW_BACKWARD, FFTW_ESTIMATE);
#endif
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			if (savedThreads != planNthreads)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(savedThreads);
#else
				fftw_plan_with_nthreads(savedThreads);
#endif
			}
#endif
		}		
		RCTOC(TIMING_FFTW_PLAN);

		delete [] N;
		if (fPlanForward == NULL || fPlanBackward == NULL)
			REPORT_ERROR("FFTW plans cannot be created");

		plans_are_set = true;
		hasForwardPlan = true;
		hasBackwardPlan = true;
		complexDataPtr=MULTIDIM_ARRAY(*fComplex);
	}
}

void FourierTransformer::setFourier(const MultidimArray<Complex> &inputFourier)
{
	RCTIC(TIMING_FFTW_COPY);

	if (!fFourier.sameShape(inputFourier))
	{
		std::cerr << " fFourier= "; fFourier.printShape(std::cerr);
		std::cerr << " inputFourier= "; inputFourier.printShape(std::cerr);
		REPORT_ERROR("BUG: incompatible shaped in setFourier part of FFTW transformer");
	}
	memcpy(MULTIDIM_ARRAY(fFourier),MULTIDIM_ARRAY(inputFourier),
		   MULTIDIM_SIZE(inputFourier)*2*sizeof(RFLOAT));
	RCTOC(TIMING_FFTW_COPY);
}

// Transform ---------------------------------------------------------------
void FourierTransformer::Transform(int sign)
{
	if (sign == FFTW_FORWARD)
	{
		if (!hasForwardPlan)
		{
			int N[3];
			switch (planNdim)
			{
			case 1: N[0] = (int)planXdim; break;
			case 2: N[0] = (int)planYdim; N[1] = (int)planXdim; break;
			case 3: N[0] = (int)planZdim; N[1] = (int)planYdim; N[2] = (int)planXdim; break;
			}
			RCTIC(TIMING_FFTW_PLAN);
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				const int savedThreads = g_fftw_plan_nthreads.load(std::memory_order_relaxed);
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
				if (savedThreads != planNthreads)
				{
#ifdef RELION_SINGLE_PRECISION
					fftwf_plan_with_nthreads(planNthreads);
#else
					fftw_plan_with_nthreads(planNthreads);
#endif
				}
#endif
#ifdef RELION_SINGLE_PRECISION
				fPlanForward = fftwf_plan_dft_r2c(planNdim, N, MULTIDIM_ARRAY(*fReal),
							  (fftwf_complex*) MULTIDIM_ARRAY(fFourier), FFTW_ESTIMATE);
#else
				fPlanForward = fftw_plan_dft_r2c(planNdim, N, MULTIDIM_ARRAY(*fReal),
							 (fftw_complex*) MULTIDIM_ARRAY(fFourier), FFTW_ESTIMATE);
#endif
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
				if (savedThreads != planNthreads)
				{
#ifdef RELION_SINGLE_PRECISION
					fftwf_plan_with_nthreads(savedThreads);
#else
					fftw_plan_with_nthreads(savedThreads);
#endif
				}
#endif
			}
			RCTOC(TIMING_FFTW_PLAN);
			if (fPlanForward == NULL)
				REPORT_ERROR("FFTW forward plan cannot be created");
			hasForwardPlan = true;
			plans_are_set = true;
		}
		RCTIC(TIMING_FFTW_EXECUTE);
		if (planIsComplex)
		{
#ifdef RELION_SINGLE_PRECISION
			fftwf_execute_dft(fPlanForward, (fftwf_complex*) MULTIDIM_ARRAY(*fComplex),
					(fftwf_complex*) MULTIDIM_ARRAY(fFourier));
#else
			fftw_execute_dft(fPlanForward, (fftw_complex*) MULTIDIM_ARRAY(*fComplex),
					(fftw_complex*) MULTIDIM_ARRAY(fFourier));
#endif
		}
		else
		{
#ifdef RELION_SINGLE_PRECISION
			fftwf_execute_dft_r2c(fPlanForward, MULTIDIM_ARRAY(*fReal),
					(fftwf_complex*) MULTIDIM_ARRAY(fFourier));
#else
			fftw_execute_dft_r2c(fPlanForward, MULTIDIM_ARRAY(*fReal),
					(fftw_complex*) MULTIDIM_ARRAY(fFourier));
#endif
		}
		RCTOC(TIMING_FFTW_EXECUTE);

		// Normalisation of the transform
		unsigned long int size = 0;
		if (fReal != NULL)
			size = MULTIDIM_SIZE(*fReal);
		else if (fComplex != NULL)
			size = MULTIDIM_SIZE(*fComplex);
		else
			REPORT_ERROR("No complex nor real data defined");

		RCTIC(TIMING_FFTW_NORMALISE);
		const RFLOAT inv_size = (RFLOAT)1.0 / (RFLOAT)size;
		const long int fsize = NZYXSIZE(fFourier);
		Complex* fdata = MULTIDIM_ARRAY(fFourier);
		const bool use_omp = (fsize > 262144)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) if(use_omp)
		for (long int n = 0; n < fsize; n++)
		{
			fdata[n].real *= inv_size;
			fdata[n].imag *= inv_size;
		}
		RCTOC(TIMING_FFTW_NORMALISE);
	}
	else if (sign == FFTW_BACKWARD)
	{
		if (!hasBackwardPlan)
		{
			int N[3];
			switch (planNdim)
			{
			case 1: N[0] = (int)planXdim; break;
			case 2: N[0] = (int)planYdim; N[1] = (int)planXdim; break;
			case 3: N[0] = (int)planZdim; N[1] = (int)planYdim; N[2] = (int)planXdim; break;
			}
			RCTIC(TIMING_FFTW_PLAN);
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				const int savedThreads = g_fftw_plan_nthreads.load(std::memory_order_relaxed);
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
				if (savedThreads != planNthreads)
				{
#ifdef RELION_SINGLE_PRECISION
					fftwf_plan_with_nthreads(planNthreads);
#else
					fftw_plan_with_nthreads(planNthreads);
#endif
				}
#endif
#ifdef RELION_SINGLE_PRECISION
				fPlanBackward = fftwf_plan_dft_c2r(planNdim, N,
							   (fftwf_complex*) MULTIDIM_ARRAY(fFourier), MULTIDIM_ARRAY(*fReal),
							   FFTW_ESTIMATE);
#else
				fPlanBackward = fftw_plan_dft_c2r(planNdim, N,
							  (fftw_complex*) MULTIDIM_ARRAY(fFourier), MULTIDIM_ARRAY(*fReal),
							  FFTW_ESTIMATE);
#endif
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
				if (savedThreads != planNthreads)
				{
#ifdef RELION_SINGLE_PRECISION
					fftwf_plan_with_nthreads(savedThreads);
#else
					fftw_plan_with_nthreads(savedThreads);
#endif
				}
#endif
			}
			RCTOC(TIMING_FFTW_PLAN);
			if (fPlanBackward == NULL)
				REPORT_ERROR("FFTW backward plan cannot be created");
			hasBackwardPlan = true;
			plans_are_set = true;
		}
		RCTIC(TIMING_FFTW_EXECUTE);
		if (planIsComplex)
		{
#ifdef RELION_SINGLE_PRECISION
			fftwf_execute_dft(fPlanBackward, (fftwf_complex*) MULTIDIM_ARRAY(fFourier),
					(fftwf_complex*) MULTIDIM_ARRAY(*fComplex));
#else
			fftw_execute_dft(fPlanBackward, (fftw_complex*) MULTIDIM_ARRAY(fFourier),
					(fftw_complex*) MULTIDIM_ARRAY(*fComplex));
#endif
		}
		else
		{
#ifdef RELION_SINGLE_PRECISION
			fftwf_execute_dft_c2r(fPlanBackward,
					(fftwf_complex*) MULTIDIM_ARRAY(fFourier), MULTIDIM_ARRAY(*fReal));
#else
			fftw_execute_dft_c2r(fPlanBackward,
					(fftw_complex*) MULTIDIM_ARRAY(fFourier), MULTIDIM_ARRAY(*fReal));
#endif
		}
		RCTOC(TIMING_FFTW_EXECUTE);
	}
}

void FourierTransformer::FourierTransform()
{
	Transform(FFTW_FORWARD);
}

void FourierTransformer::inverseFourierTransform()
{
	Transform(FFTW_BACKWARD);
}

// Inforce Hermitian symmetry ---------------------------------------------
void FourierTransformer::enforceHermitianSymmetry()
{
	int ndim = 3;
	if (ZSIZE(*fReal) == 1)
	{
		ndim = 2;
		if (YSIZE(*fReal) == 1)
			ndim = 1;
	}
	long int yHalf = YSIZE(*fReal) / 2;
	if (YSIZE(*fReal) % 2 == 0)
		yHalf--;
	long int zHalf = ZSIZE(*fReal) / 2;
	if (ZSIZE(*fReal) % 2 == 0)
		zHalf--;
	switch (ndim)
	{
	case 2:
		for (long int i = 1; i <= yHalf; i++)
		{
			long int isym = intWRAP(-i, 0, YSIZE(*fReal) - 1);
			Complex mean = 0.5 * (DIRECT_A2D_ELEM(fFourier, i, 0) + conj(DIRECT_A2D_ELEM(fFourier, isym, 0)));
			DIRECT_A2D_ELEM(fFourier, i, 0) = mean;
			DIRECT_A2D_ELEM(fFourier, isym, 0) = conj(mean);
		}
		break;
	case 3:
		for (long int k  =0; k < ZSIZE(*fReal); k++)
		{
			long int ksym = intWRAP(-k, 0, ZSIZE(*fReal) - 1);
			for (long int i = 1; i <= yHalf; i++)
			{
				long int isym = intWRAP(-i, 0, YSIZE(*fReal) - 1);
				Complex mean = 0.5 * (DIRECT_A3D_ELEM(fFourier, k, i, 0) + conj(DIRECT_A3D_ELEM(fFourier, ksym, isym, 0)));
				DIRECT_A3D_ELEM(fFourier, k, i, 0) = mean;
				DIRECT_A3D_ELEM(fFourier, ksym, isym, 0) = conj(mean);
			}
		}
		for (long int k = 1; k <= zHalf; k++)
		{
			long int ksym = intWRAP(-k, 0, ZSIZE(*fReal) - 1);
			Complex mean = 0.5*(DIRECT_A3D_ELEM(fFourier, k, 0, 0) + conj(DIRECT_A3D_ELEM(fFourier, ksym, 0, 0)));
			DIRECT_A3D_ELEM(fFourier, k, 0, 0) = mean;
			DIRECT_A3D_ELEM(fFourier, ksym, 0, 0) = conj(mean);
		}
		break;
	}
}


void randomizePhasesBeyondFourier(MultidimArray<Complex> &FT, int index, RandomStream *rng)
{
	const long int zdim = ZSIZE(FT);
	const long int ydim = YSIZE(FT);
	const long int xdim = XSIZE(FT);
	const long int index2 = (long int)index * (long int)index;
	const bool use_omp = (zdim > 1 && NZYXSIZE(FT) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	if (!use_omp)
	{
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
		{
			if (kp*kp + ip*ip + jp*jp >= index2)
			{
				RFLOAT mag = abs(DIRECT_A3D_ELEM(FT, k, i, j));
				RFLOAT phas = rng ? rng->unif(0., 2.*PI) : rnd_unif(0., 2.*PI);
				RFLOAT s, c;
#ifdef RELION_SINGLE_PRECISION
				SINCOSF(phas, &s, &c);
#else
				SINCOS(phas, &s, &c);
#endif
				DIRECT_A3D_ELEM(FT, k, i, j) = Complex(mag * c, mag * s);
			}
		}
		return;
	}

	// Preserve exact sequential RNG draw order in FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT),
	// while parallelizing the expensive abs/sin/cos trig across OpenMP threads per k-chunk.
	const long int k_chunk = 8;
	const long int slice_sz = ydim * xdim;
	std::vector<RFLOAT> phases((size_t)k_chunk * (size_t)slice_sz);
	for (long int k0 = 0; k0 < zdim; k0 += k_chunk)
	{
		const long int k_end = std::min(zdim, k0 + k_chunk);
		for (long int k = k0; k < k_end; k++)
		{
			const long int kp = (k < xdim) ? k : k - zdim;
			const long int kp2 = kp * kp;
			RFLOAT *p_slice = &phases[(size_t)(k - k0) * (size_t)slice_sz];
			for (long int i = 0; i < ydim; i++)
			{
				const long int ip = (i < xdim) ? i : i - ydim;
				const long int kp2_ip2 = kp2 + ip * ip;
				RFLOAT *p_row = p_slice + (size_t)i * (size_t)xdim;
				if (kp2_ip2 >= index2)
				{
					for (long int j = 0; j < xdim; j++)
						p_row[j] = rng ? rng->unif(0., 2.*PI) : rnd_unif(0., 2.*PI);
				}
				else
				{
					const long int rem = index2 - kp2_ip2;
					for (long int j = 0; j < xdim; j++)
					{
						if (j * j >= rem)
							p_row[j] = rng ? rng->unif(0., 2.*PI) : rnd_unif(0., 2.*PI);
					}
				}
			}
		}

		const bool use_omp_chunk = ((k_end - k0) > 1)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) if(use_omp_chunk)
		for (long int k = k0; k < k_end; k++)
		{
			const long int kp = (k < xdim) ? k : k - zdim;
			const long int kp2 = kp * kp;
			const RFLOAT *p_slice = &phases[(size_t)(k - k0) * (size_t)slice_sz];
			for (long int i = 0; i < ydim; i++)
			{
				const long int ip = (i < xdim) ? i : i - ydim;
				const long int kp2_ip2 = kp2 + ip * ip;
				const RFLOAT *p_row = p_slice + (size_t)i * (size_t)xdim;
				Complex *ft_row = &DIRECT_A3D_ELEM(FT, k, i, 0);
				for (long int j = 0; j < xdim; j++)
				{
					if (kp2_ip2 + j * j >= index2)
					{
						const RFLOAT mag = abs(ft_row[j]);
						const RFLOAT phas = p_row[j];
						RFLOAT s, c;
#ifdef RELION_SINGLE_PRECISION
						SINCOSF(phas, &s, &c);
#else
						SINCOS(phas, &s, &c);
#endif
						ft_row[j] = Complex(mag * c, mag * s);
					}
				}
			}
		}
	}
}

void randomizePhasesBeyond(MultidimArray<RFLOAT> &v, int index, RandomStream *rng)
{
	MultidimArray< Complex > FT;
	FourierTransformer transformer;

	transformer.FourierTransform(v, FT, false);
	randomizePhasesBeyondFourier(FT, index, rng);

	// Inverse transform
	transformer.inverseFourierTransform();

}

// Fourier ring correlation -----------------------------------------------
// from precalculated Fourier Transforms, and without sampling rate etc.
void getFSC(MultidimArray< Complex > &FT1,
			MultidimArray< Complex > &FT2,
			MultidimArray< RFLOAT > &fsc)
{
	if (!FT1.sameShape(FT2))
		REPORT_ERROR("fourierShellCorrelation ERROR: MultidimArrays have different shapes!");

	const long int zdim = ZSIZE(FT1);
	const long int ydim = YSIZE(FT1);
	const long int xdim = XSIZE(FT1);
	MultidimArray<RFLOAT> num(xdim), den1(xdim), den2(xdim);
	num.initZeros();
	den1.initZeros();
	den2.initZeros();
	fsc.initZeros(num);

	const long int max_r2_skip = xdim * xdim;
	const bool use_omp = (zdim > 1 && NZYXSIZE(FT1) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	if (use_omp)
	{
		int nthreads = 1;
#ifdef _OPENMP
		nthreads = omp_get_max_threads();
#endif
		std::vector<RFLOAT> t_num((size_t)nthreads * (size_t)xdim, 0.);
		std::vector<RFLOAT> t_den1((size_t)nthreads * (size_t)xdim, 0.);
		std::vector<RFLOAT> t_den2((size_t)nthreads * (size_t)xdim, 0.);

		#pragma omp parallel num_threads(nthreads)
		{
			int tid = 0;
#ifdef _OPENMP
			tid = omp_get_thread_num();
#endif
			RFLOAT *lnum  = &t_num[(size_t)tid * (size_t)xdim];
			RFLOAT *lden1 = &t_den1[(size_t)tid * (size_t)xdim];
			RFLOAT *lden2 = &t_den2[(size_t)tid * (size_t)xdim];

			#pragma omp for schedule(static)
			for (long int k = 0; k < zdim; k++)
			{
				const long int kp = (k < xdim) ? k : k - zdim;
				const long int kp2 = kp * kp;
				if (kp2 >= max_r2_skip) continue;
				for (long int i = 0; i < ydim; i++)
				{
					const long int ip = (i < xdim) ? i : i - ydim;
					const long int kp2_ip2 = kp2 + ip * ip;
					if (kp2_ip2 >= max_r2_skip) continue;
					const Complex *r1 = &DIRECT_A3D_ELEM(FT1, k, i, 0);
					const Complex *r2 = &DIRECT_A3D_ELEM(FT2, k, i, 0);
					for (long int j = 0; j < xdim; j++)
					{
						const long int r2_int = kp2_ip2 + j * j;
						if (r2_int >= max_r2_skip) break;
						const int idx = ROUND(sqrt((RFLOAT)r2_int));
						if (idx >= xdim) break;
						const RFLOAT a1 = r1[j].real, b1 = r1[j].imag;
						const RFLOAT a2 = r2[j].real, b2 = r2[j].imag;
						lnum[idx]  += a1 * a2 + b1 * b2;
						lden1[idx] += a1 * a1 + b1 * b1;
						lden2[idx] += a2 * a2 + b2 * b2;
					}
				}
			}
		}

		for (int t = 0; t < nthreads; t++)
		{
			const RFLOAT *lnum  = &t_num[(size_t)t * (size_t)xdim];
			const RFLOAT *lden1 = &t_den1[(size_t)t * (size_t)xdim];
			const RFLOAT *lden2 = &t_den2[(size_t)t * (size_t)xdim];
			for (long int idx = 0; idx < xdim; idx++)
			{
				DIRECT_A1D_ELEM(num, idx)  += lnum[idx];
				DIRECT_A1D_ELEM(den1, idx) += lden1[idx];
				DIRECT_A1D_ELEM(den2, idx) += lden2[idx];
			}
		}
	}
	else
	{
		for (long int k = 0; k < zdim; k++)
		{
			const long int kp = (k < xdim) ? k : k - zdim;
			const long int kp2 = kp * kp;
			if (kp2 >= max_r2_skip) continue;
			for (long int i = 0; i < ydim; i++)
			{
				const long int ip = (i < xdim) ? i : i - ydim;
				const long int kp2_ip2 = kp2 + ip * ip;
				if (kp2_ip2 >= max_r2_skip) continue;
				const Complex *r1 = &DIRECT_A3D_ELEM(FT1, k, i, 0);
				const Complex *r2 = &DIRECT_A3D_ELEM(FT2, k, i, 0);
				for (long int j = 0; j < xdim; j++)
				{
					const long int r2_int = kp2_ip2 + j * j;
					if (r2_int >= max_r2_skip) break;
					const int idx = ROUND(sqrt((RFLOAT)r2_int));
					if (idx >= xdim) break;
					const RFLOAT a1 = r1[j].real, b1 = r1[j].imag;
					const RFLOAT a2 = r2[j].real, b2 = r2[j].imag;
					DIRECT_A1D_ELEM(num, idx)  += a1 * a2 + b1 * b2;
					DIRECT_A1D_ELEM(den1, idx) += a1 * a1 + b1 * b1;
					DIRECT_A1D_ELEM(den2, idx) += a2 * a2 + b2 * b2;
				}
			}
		}
	}

	FOR_ALL_ELEMENTS_IN_ARRAY1D(fsc)
	{
		fsc(i) = num(i)/sqrt(den1(i)*den2(i));
	}

}


void getFSC(MultidimArray< RFLOAT > &m1,
			MultidimArray< RFLOAT > &m2,
			MultidimArray< RFLOAT > &fsc)
{
	MultidimArray< Complex > FT1, FT2;
	FourierTransformer transformer;
	transformer.FourierTransform(m1, FT1);
	transformer.FourierTransform(m2, FT2);
	getFSC(FT1, FT2, fsc);
}

void getAmplitudeCorrelationAndDifferentialPhaseResidual(MultidimArray< Complex > &FT1,
			MultidimArray< Complex > &FT2,
			MultidimArray< RFLOAT > &acorr,
			MultidimArray< RFLOAT > &dpr)
{

	MultidimArray< int > radial_count(XSIZE(FT1));
	MultidimArray<RFLOAT> num, mu1, mu2, sig1, sig2;
	Matrix1D<RFLOAT> f(3);
	mu1.initZeros(radial_count);
	mu2.initZeros(radial_count);
	sig1.initZeros(radial_count);
	sig2.initZeros(radial_count);
	acorr.initZeros(radial_count);
	dpr.initZeros(radial_count);
	num.initZeros(radial_count);
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT1)
	{
		// Amplitudes
		int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		if (idx >= XSIZE(FT1))
			continue;
		RFLOAT abs1 = abs(DIRECT_A3D_ELEM(FT1, k, i, j));
		RFLOAT abs2 = abs(DIRECT_A3D_ELEM(FT2, k, i, j));
		mu1(idx)+= abs1;
		mu2(idx)+= abs2;
		radial_count(idx)++;

		//phases
		RFLOAT phas1 = RAD2DEG(atan2((DIRECT_A3D_ELEM(FT1, k, i, j)).imag, (DIRECT_A3D_ELEM(FT1, k, i, j)).real));
		RFLOAT phas2 = RAD2DEG(atan2((DIRECT_A3D_ELEM(FT2, k, i, j)).imag, (DIRECT_A3D_ELEM(FT2, k, i, j)).real));
		RFLOAT delta_phas = phas1 - phas2;
		if (delta_phas > 180.)
			delta_phas -= 360.;
		else if (delta_phas < -180.)
			delta_phas += 360.;
		dpr(idx) += delta_phas*delta_phas*(abs1+abs2);
		num(idx) += (abs1+abs2);
	}

	// Get average amplitudes in each shell for both maps
	FOR_ALL_ELEMENTS_IN_ARRAY1D(mu1)
	{
		if (radial_count(i) > 0)
		{
			mu1(i) /= radial_count(i);
			mu2(i) /= radial_count(i);
			dpr(i) = sqrt(dpr(i)/num(i));
		}
	}

	// Now calculate Pearson's correlation coefficient
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT1)
	{
		int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		if (idx >= XSIZE(FT1))
			continue;
		RFLOAT z1=abs(DIRECT_A3D_ELEM(FT1, k, i, j)) - mu1(idx);
		RFLOAT z2=abs(DIRECT_A3D_ELEM(FT2, k, i, j)) - mu2(idx);
		acorr(idx)	+= z1*z2;
		sig1(idx) += z1*z1;
		sig2(idx) += z2*z2;
	}

	FOR_ALL_ELEMENTS_IN_ARRAY1D(acorr)
	{
		RFLOAT aux = sqrt(sig1(i))*sqrt(sig2(i));
		if (aux > 0.)
			acorr(i) /= sqrt(sig1(i))*sqrt(sig2(i));
		else
			acorr(i) = 1.;
	}

}

void getCosDeltaPhase(MultidimArray< Complex > &FT1,
					  MultidimArray< Complex > &FT2,
					  MultidimArray< RFLOAT > &cosPhi)
{
	MultidimArray< int > radial_count(XSIZE(FT1));
	cosPhi.initZeros(XSIZE(FT1));

	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT1)
	{
		int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		if (idx >= XSIZE(FT1))
			continue;

		RFLOAT phas1 = RAD2DEG(atan2((DIRECT_A3D_ELEM(FT1, k, i, j)).imag, (DIRECT_A3D_ELEM(FT1, k, i, j)).real));
		RFLOAT phas2 = RAD2DEG(atan2((DIRECT_A3D_ELEM(FT2, k, i, j)).imag, (DIRECT_A3D_ELEM(FT2, k, i, j)).real));
		cosPhi(idx) += cos(phas1 - phas2);
		radial_count(idx) ++;
	}

	FOR_ALL_ELEMENTS_IN_ARRAY1D(cosPhi)
	{
		if (radial_count(i) > 0)
			cosPhi(i) /= radial_count(i);
	}
}

void getAmplitudeCorrelationAndDifferentialPhaseResidual(MultidimArray< RFLOAT > &m1,
			MultidimArray< RFLOAT > &m2,
			MultidimArray< RFLOAT > &acorr,
			MultidimArray< RFLOAT > &dpr)
{
	MultidimArray< Complex > FT1, FT2;
	FourierTransformer transformer;
	transformer.FourierTransform(m1, FT1);
	transformer.FourierTransform(m2, FT2);
	getAmplitudeCorrelationAndDifferentialPhaseResidual(FT1, FT2, acorr, dpr);
}


/*
void selfScaleToSizeFourier(long int Ydim, long int Xdim, MultidimArray<RFLOAT>& Mpmem, int nThreads)
{

	//Mmem = *this
	//memory for fourier transform output
	MultidimArray<Complex > MmemFourier;
	// Perform the Fourier transform
	FourierTransformer transformerM;
	transformerM.setThreadsNumber(nThreads);
	transformerM.FourierTransform(Mpmem, MmemFourier, true);

	// Create space for the downsampled image and its Fourier transform
	Mpmem.resize(Ydim, Xdim);
	MultidimArray<Complex > MpmemFourier;
	FourierTransformer transformerMp;
	transformerMp.setReal(Mpmem);
	transformerMp.getFourierAlias(MpmemFourier);
	long int ihalf = XMIPP_MIN((YSIZE(MpmemFourier)/2+1),(YSIZE(MmemFourier)/2+1));
	long int xsize = XMIPP_MIN((XSIZE(MmemFourier)),(XSIZE(MpmemFourier)));
	//Init with zero
	MpmemFourier.initZeros();
	for (long int i=0; i<ihalf; i++)
		for (long int j=0; j<xsize; j++)
			MpmemFourier(i,j)=MmemFourier(i,j);
	for (long int i=YSIZE(MpmemFourier)-1, n=1; n < ihalf-1; i--, n++)
	{
		long int ip = YSIZE(MmemFourier) - n;
		for (long int j=0; j<xsize; j++)
			MpmemFourier(i,j)=MmemFourier(ip,j);
	}

	// Transform data
	transformerMp.inverseFourierTransform();
}
*/


void getAbMatricesForShiftImageInFourierTransform(MultidimArray<Complex > &in,
		MultidimArray<Complex > &out,
		  RFLOAT oridim, RFLOAT xshift, RFLOAT yshift, RFLOAT zshift)
{
	out.resize(in);
	RFLOAT dotp, a, b, x, y, z;
	switch (in.getDim())
	{
	case 1:
		xshift /= -oridim;
		for (long int j = 0; j < XSIZE(in); j++)
		{
			x = j;
			dotp = 2 * PI * (x * xshift);
#ifdef RELION_SINGLE_PRECISION
						SINCOSF(dotp, &b, &a);
#else
						SINCOS(dotp, &b, &a);
#endif
			DIRECT_A1D_ELEM(out, j) = Complex(a, b);
		}
		break;
	case 2:
		xshift /= -oridim;
		yshift /= -oridim;
		for (long int i=0; i<XSIZE(in); i++)
			for (long int j=0; j<XSIZE(in); j++)
			{
				x = j;
				y = i;
				dotp = 2 * PI * (x * xshift + y * yshift);
#ifdef RELION_SINGLE_PRECISION
				SINCOSF(dotp, &b, &a);
#else
				SINCOS(dotp, &b, &a);
#endif
				DIRECT_A2D_ELEM(out, i, j) = Complex(a, b);
			}
		for (long int i=YSIZE(in)-1; i>=XSIZE(in); i--)
		{
			y = i - YSIZE(in);
			for (long int j=0; j<XSIZE(in); j++)
			{
				x = j;
				dotp = 2 * PI * (x * xshift + y * yshift);
#ifdef RELION_SINGLE_PRECISION
				SINCOSF(dotp, &b, &a);
#else
				SINCOS(dotp, &b, &a);
#endif
				DIRECT_A2D_ELEM(out, i, j) = Complex(a, b);
			}
		}
		break;
	case 3:
		xshift /= -oridim;
		yshift /= -oridim;
		zshift /= -oridim;
		for (long int k=0; k<ZSIZE(in); k++)
		{
			z = (k < XSIZE(in)) ? k : k - ZSIZE(in);
			for (long int i=0; i<YSIZE(in); i++)
			{
				y = (i < XSIZE(in)) ? i : i - YSIZE(in);
				for (long int j=0; j<XSIZE(in); j++)
				{
					x = j;
					dotp = 2 * PI * (x * xshift + y * yshift + z * zshift);
#ifdef RELION_SINGLE_PRECISION
					SINCOSF(dotp, &b, &a);
#else
					SINCOS(dotp, &b, &a);
#endif
					DIRECT_A3D_ELEM(out, k, i, j) = Complex(a, b);
				}
			}
		}
		break;
	default:
		REPORT_ERROR("getAbMatricesForShiftImageInFourierTransform ERROR: dimension should be 1, 2 or 3!");
	}
}

void shiftImageInFourierTransformWithTabSincos(MultidimArray<Complex > &in,
								  MultidimArray<Complex > &out,
								  RFLOAT oridim, long int newdim,
								  TabSine& tabsin, TabCosine& tabcos,
								  RFLOAT xshift, RFLOAT yshift, RFLOAT zshift)
{
	RFLOAT a = 0., b = 0., c = 0., d = 0., ac = 0., bd = 0., ab_cd = 0., dotp = 0., x = 0., y = 0., z = 0.;
	RFLOAT twopi = 2. * PI;

	if (&in == &out)
		REPORT_ERROR("shiftImageInFourierTransformWithTabSincos ERROR: Input and output images should be different!");
	// Check size of the input array
	if ( (YSIZE(in) > 1) && ( (YSIZE(in)/2 + 1) != XSIZE(in) ) )
		REPORT_ERROR("shiftImageInFourierTransformWithTabSincos ERROR: the Fourier transform should be of an image with equal sizes in all dimensions!");

	long int newhdim = newdim/2 + 1;
	if (newhdim > XSIZE(in))
		REPORT_ERROR("shiftImageInFourierTransformWithTabSincos ERROR: 'newdim' should be equal or smaller than the size of the original array!");

	// Initialise output array
	out.clear();
	switch (in.getDim())
	{
	case 2: out.initZeros(newdim, newhdim); break;
	case 3: out.initZeros(newdim, newdim, newhdim); break;
	default: REPORT_ERROR("shiftImageInFourierTransformWithTabSincos ERROR: dimension should be 2 or 3!");
	}

	if (in.getDim() == 2)
	{
		xshift /= -oridim;
		yshift /= -oridim;
		if ( (ABS(xshift) < XMIPP_EQUAL_ACCURACY) && (ABS(yshift) < XMIPP_EQUAL_ACCURACY) )
		{
			windowFourierTransform(in, out, newdim);
			return;
		}

		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(out)
		{
			dotp = twopi * (jp * xshift + ip * yshift);

			a = tabcos(dotp);
			b = tabsin(dotp);
			c = DIRECT_A2D_ELEM(in, i, j).real;
			d = DIRECT_A2D_ELEM(in, i, j).imag;
			ac = a * c;
			bd = b * d;
			ab_cd = (a + b) * (c + d);
			DIRECT_A2D_ELEM(out, i, j) = Complex(ac - bd, ab_cd - ac - bd);
		}
	}
	else if (in.getDim() == 3)
	{
		xshift /= -oridim;
		yshift /= -oridim;
		zshift /= -oridim;
		if ( (ABS(xshift) < XMIPP_EQUAL_ACCURACY) && (ABS(yshift) < XMIPP_EQUAL_ACCURACY) && (ABS(zshift) < XMIPP_EQUAL_ACCURACY) )
		{
			windowFourierTransform(in, out, newdim);
			return;
		}

		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(out)
		{
			dotp = twopi * (jp * xshift + ip * yshift + kp * zshift);

			a = tabcos(dotp);
			b = tabsin(dotp);
			c = DIRECT_A3D_ELEM(in, k, i, j).real;
			d = DIRECT_A3D_ELEM(in, k, i, j).imag;
			ac = a * c;
			bd = b * d;
			ab_cd = (a + b) * (c + d);
			DIRECT_A3D_ELEM(out, k, i, j) = Complex(ac - bd, ab_cd - ac - bd);
		}
	}
}

// Shift an image through phase-shifts in its Fourier Transform (separable 1D phase tables)
void shiftImageInFourierTransform(MultidimArray<Complex > &in,
								  MultidimArray<Complex > &out,
								  RFLOAT oridim, RFLOAT xshift, RFLOAT yshift, RFLOAT zshift)
{
	if (&out != &in)
		out.reshape(in);
	const long int xdim = XSIZE(in);
	const long int ydim = YSIZE(in);
	const long int zdim = ZSIZE(in);
	static constexpr long int STACK_DIM = 512;
	switch (in.getDim())
	{
	case 1:
	{
		xshift /= -oridim;
		if (ABS(xshift) < XMIPP_EQUAL_ACCURACY)
		{
			if (&out != &in) out = in;
			return;
		}
		const RFLOAT twopi_x = 2.0 * PI * xshift;
		const Complex* in_p = MULTIDIM_ARRAY(in);
		Complex* out_p = MULTIDIM_ARRAY(out);
		for (long int j = 0; j < xdim; j++)
		{
			RFLOAT a, b;
			RFLOAT dotp = twopi_x * j;
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(dotp, &b, &a);
#else
			SINCOS(dotp, &b, &a);
#endif
			const RFLOAT c = in_p[j].real;
			const RFLOAT d = in_p[j].imag;
			out_p[j] = Complex(a * c - b * d, a * d + b * c);
		}
		break;
	}
	case 2:
	{
		xshift /= -oridim;
		yshift /= -oridim;
		if (ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY)
		{
			if (&out != &in) out = in;
			return;
		}
		const RFLOAT twopi_x = 2.0 * PI * xshift;
		const RFLOAT twopi_y = 2.0 * PI * yshift;
		RFLOAT stack_cx[STACK_DIM], stack_sx[STACK_DIM];
		std::vector<RFLOAT> heap_cx, heap_sx;
		RFLOAT *cx = stack_cx, *sx = stack_sx;
		if (xdim > STACK_DIM)
		{
			heap_cx.resize(xdim); heap_sx.resize(xdim);
			cx = heap_cx.data(); sx = heap_sx.data();
		}
		for (long int j = 0; j < xdim; j++)
		{
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_x * j, &sx[j], &cx[j]);
#else
			SINCOS(twopi_x * j, &sx[j], &cx[j]);
#endif
		}
		for (long int i = 0; i < ydim; i++)
		{
			const RFLOAT y = (i < xdim) ? (RFLOAT)i : (RFLOAT)(i - ydim);
			RFLOAT sy, cy;
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_y * y, &sy, &cy);
#else
			SINCOS(twopi_y * y, &sy, &cy);
#endif
			const Complex* in_row = &DIRECT_A2D_ELEM(in, i, 0);
			Complex* out_row = &DIRECT_A2D_ELEM(out, i, 0);
			for (long int j = 0; j < xdim; j++)
			{
				const RFLOAT a = cx[j] * cy - sx[j] * sy;
				const RFLOAT b = sx[j] * cy + cx[j] * sy;
				const RFLOAT c = in_row[j].real;
				const RFLOAT d = in_row[j].imag;
				out_row[j] = Complex(a * c - b * d, a * d + b * c);
			}
		}
		break;
	}
	case 3:
	{
		xshift /= -oridim;
		yshift /= -oridim;
		zshift /= -oridim;
		if (ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY && ABS(zshift) < XMIPP_EQUAL_ACCURACY)
		{
			if (&out != &in) out = in;
			return;
		}
		const RFLOAT twopi_x = 2.0 * PI * xshift;
		const RFLOAT twopi_y = 2.0 * PI * yshift;
		const RFLOAT twopi_z = 2.0 * PI * zshift;
		RFLOAT stack_cx[STACK_DIM], stack_sx[STACK_DIM], stack_cy[STACK_DIM], stack_sy[STACK_DIM];
		std::vector<RFLOAT> heap_cx, heap_sx, heap_cy, heap_sy;
		RFLOAT *cx = stack_cx, *sx = stack_sx, *cy = stack_cy, *sy = stack_sy;
		if (xdim > STACK_DIM)
		{
			heap_cx.resize(xdim); heap_sx.resize(xdim);
			cx = heap_cx.data(); sx = heap_sx.data();
		}
		if (ydim > STACK_DIM)
		{
			heap_cy.resize(ydim); heap_sy.resize(ydim);
			cy = heap_cy.data(); sy = heap_sy.data();
		}
		for (long int j = 0; j < xdim; j++)
		{
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_x * j, &sx[j], &cx[j]);
#else
			SINCOS(twopi_x * j, &sx[j], &cx[j]);
#endif
		}
		for (long int i = 0; i < ydim; i++)
		{
			const RFLOAT y = (i < xdim) ? (RFLOAT)i : (RFLOAT)(i - ydim);
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_y * y, &sy[i], &cy[i]);
#else
			SINCOS(twopi_y * y, &sy[i], &cy[i]);
#endif
		}
		const bool use_omp = (NZYXSIZE(in) > 262144)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) if(use_omp)
		for (long int k = 0; k < zdim; k++)
		{
			const RFLOAT z = (k < xdim) ? (RFLOAT)k : (RFLOAT)(k - zdim);
			RFLOAT sz, cz;
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_z * z, &sz, &cz);
#else
			SINCOS(twopi_z * z, &sz, &cz);
#endif
			for (long int i = 0; i < ydim; i++)
			{
				const RFLOAT cyz = cy[i] * cz - sy[i] * sz;
				const RFLOAT syz = sy[i] * cz + cy[i] * sz;
				const Complex* in_row = &DIRECT_A3D_ELEM(in, k, i, 0);
				Complex* out_row = &DIRECT_A3D_ELEM(out, k, i, 0);
				for (long int j = 0; j < xdim; j++)
				{
					const RFLOAT a = cx[j] * cyz - sx[j] * syz;
					const RFLOAT b = sx[j] * cyz + cx[j] * syz;
					const RFLOAT c = in_row[j].real;
					const RFLOAT d = in_row[j].imag;
					out_row[j] = Complex(a * c - b * d, a * d + b * c);
				}
			}
		}
		break;
	}
	default:
		REPORT_ERROR("shiftImageInFourierTransform ERROR: dimension should be 1, 2 or 3!");
	}
}

void shiftImagePairInFourierTransform(const MultidimArray<Complex > &in1,
									  MultidimArray<Complex > &out1,
									  const MultidimArray<Complex > &in2,
									  MultidimArray<Complex > &out2,
									  RFLOAT oridim, RFLOAT xshift, RFLOAT yshift, RFLOAT zshift)
{
	if (!in1.sameShape(in2))
	{
		MultidimArray<Complex> &m1 = const_cast<MultidimArray<Complex> &>(in1);
		MultidimArray<Complex> &m2 = const_cast<MultidimArray<Complex> &>(in2);
		shiftImageInFourierTransform(m1, out1, oridim, xshift, yshift, zshift);
		shiftImageInFourierTransform(m2, out2, oridim, xshift, yshift, zshift);
		return;
	}
	if (&out1 != &in1)
		out1.reshape(in1);
	if (&out2 != &in2)
		out2.reshape(in2);

	const long int xdim = XSIZE(in1);
	const long int ydim = YSIZE(in1);
	const long int zdim = ZSIZE(in1);
	static constexpr long int STACK_DIM = 512;

	switch (in1.getDim())
	{
	case 1:
	{
		xshift /= -oridim;
		if (ABS(xshift) < XMIPP_EQUAL_ACCURACY)
		{
			if (&out1 != &in1) out1 = in1;
			if (&out2 != &in2) out2 = in2;
			return;
		}
		const RFLOAT twopi_x = 2.0 * PI * xshift;
		const Complex *p1 = MULTIDIM_ARRAY(in1);
		const Complex *p2 = MULTIDIM_ARRAY(in2);
		Complex *o1 = MULTIDIM_ARRAY(out1);
		Complex *o2 = MULTIDIM_ARRAY(out2);
		for (long int j = 0; j < xdim; j++)
		{
			RFLOAT a, b;
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_x * j, &b, &a);
#else
			SINCOS(twopi_x * j, &b, &a);
#endif
			const RFLOAT c1 = p1[j].real, d1 = p1[j].imag;
			const RFLOAT c2 = p2[j].real, d2 = p2[j].imag;
			o1[j] = Complex(a * c1 - b * d1, a * d1 + b * c1);
			o2[j] = Complex(a * c2 - b * d2, a * d2 + b * c2);
		}
		break;
	}
	case 2:
	{
		xshift /= -oridim;
		yshift /= -oridim;
		if (ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY)
		{
			if (&out1 != &in1) out1 = in1;
			if (&out2 != &in2) out2 = in2;
			return;
		}
		const RFLOAT twopi_x = 2.0 * PI * xshift;
		const RFLOAT twopi_y = 2.0 * PI * yshift;
		RFLOAT stack_cx[STACK_DIM], stack_sx[STACK_DIM];
		std::vector<RFLOAT> heap_cx, heap_sx;
		RFLOAT *cx = stack_cx, *sx = stack_sx;
		if (xdim > STACK_DIM)
		{
			heap_cx.resize(xdim); heap_sx.resize(xdim);
			cx = heap_cx.data(); sx = heap_sx.data();
		}
		for (long int j = 0; j < xdim; j++)
		{
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_x * j, &sx[j], &cx[j]);
#else
			SINCOS(twopi_x * j, &sx[j], &cx[j]);
#endif
		}
		for (long int i = 0; i < ydim; i++)
		{
			const RFLOAT y = (i < xdim) ? (RFLOAT)i : (RFLOAT)(i - ydim);
			RFLOAT sy, cy;
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_y * y, &sy, &cy);
#else
			SINCOS(twopi_y * y, &sy, &cy);
#endif
			const Complex *in1_row = &DIRECT_A2D_ELEM(in1, i, 0);
			const Complex *in2_row = &DIRECT_A2D_ELEM(in2, i, 0);
			Complex *out1_row = &DIRECT_A2D_ELEM(out1, i, 0);
			Complex *out2_row = &DIRECT_A2D_ELEM(out2, i, 0);
			for (long int j = 0; j < xdim; j++)
			{
				const RFLOAT a = cx[j] * cy - sx[j] * sy;
				const RFLOAT b = sx[j] * cy + cx[j] * sy;
				const RFLOAT c1 = in1_row[j].real, d1 = in1_row[j].imag;
				const RFLOAT c2 = in2_row[j].real, d2 = in2_row[j].imag;
				out1_row[j] = Complex(a * c1 - b * d1, a * d1 + b * c1);
				out2_row[j] = Complex(a * c2 - b * d2, a * d2 + b * c2);
			}
		}
		break;
	}
	case 3:
	{
		xshift /= -oridim;
		yshift /= -oridim;
		zshift /= -oridim;
		if (ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY && ABS(zshift) < XMIPP_EQUAL_ACCURACY)
		{
			if (&out1 != &in1) out1 = in1;
			if (&out2 != &in2) out2 = in2;
			return;
		}
		const RFLOAT twopi_x = 2.0 * PI * xshift;
		const RFLOAT twopi_y = 2.0 * PI * yshift;
		const RFLOAT twopi_z = 2.0 * PI * zshift;
		RFLOAT stack_cx[STACK_DIM], stack_sx[STACK_DIM], stack_cy[STACK_DIM], stack_sy[STACK_DIM];
		std::vector<RFLOAT> heap_cx, heap_sx, heap_cy, heap_sy;
		RFLOAT *cx = stack_cx, *sx = stack_sx, *cy = stack_cy, *sy = stack_sy;
		if (xdim > STACK_DIM)
		{
			heap_cx.resize(xdim); heap_sx.resize(xdim);
			cx = heap_cx.data(); sx = heap_sx.data();
		}
		if (ydim > STACK_DIM)
		{
			heap_cy.resize(ydim); heap_sy.resize(ydim);
			cy = heap_cy.data(); sy = heap_sy.data();
		}
		for (long int j = 0; j < xdim; j++)
		{
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_x * j, &sx[j], &cx[j]);
#else
			SINCOS(twopi_x * j, &sx[j], &cx[j]);
#endif
		}
		for (long int i = 0; i < ydim; i++)
		{
			const RFLOAT y = (i < xdim) ? (RFLOAT)i : (RFLOAT)(i - ydim);
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_y * y, &sy[i], &cy[i]);
#else
			SINCOS(twopi_y * y, &sy[i], &cy[i]);
#endif
		}
		const bool use_omp = (NZYXSIZE(in1) > 262144)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) if(use_omp)
		for (long int k = 0; k < zdim; k++)
		{
			const RFLOAT z = (k < xdim) ? (RFLOAT)k : (RFLOAT)(k - zdim);
			RFLOAT sz, cz;
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_z * z, &sz, &cz);
#else
			SINCOS(twopi_z * z, &sz, &cz);
#endif
			for (long int i = 0; i < ydim; i++)
			{
				const RFLOAT cyz = cy[i] * cz - sy[i] * sz;
				const RFLOAT syz = sy[i] * cz + cy[i] * sz;
				const Complex *in1_row = &DIRECT_A3D_ELEM(in1, k, i, 0);
				const Complex *in2_row = &DIRECT_A3D_ELEM(in2, k, i, 0);
				Complex *out1_row = &DIRECT_A3D_ELEM(out1, k, i, 0);
				Complex *out2_row = &DIRECT_A3D_ELEM(out2, k, i, 0);
				for (long int j = 0; j < xdim; j++)
				{
					const RFLOAT a = cx[j] * cyz - sx[j] * syz;
					const RFLOAT b = sx[j] * cyz + cx[j] * syz;
					const RFLOAT c1 = in1_row[j].real, d1 = in1_row[j].imag;
					const RFLOAT c2 = in2_row[j].real, d2 = in2_row[j].imag;
					out1_row[j] = Complex(a * c1 - b * d1, a * d1 + b * c1);
					out2_row[j] = Complex(a * c2 - b * d2, a * d2 + b * c2);
				}
			}
		}
		break;
	}
	default:
		REPORT_ERROR("shiftImagePairInFourierTransform ERROR: dimension should be 1, 2 or 3!");
	}
}

// Shift an image through phase-shifts in its Fourier Transform (without pretabulated sine and cosine)
void shiftImageInContinuousFourierTransform(MultidimArray<Complex > &in, MultidimArray<Complex > &out,
                                            RFLOAT oridim, RFLOAT xshift, RFLOAT yshift, RFLOAT zshift)
{
	out.resize(in);
	RFLOAT dotp, a, b, c, d, ac, bd, ab_cd, x, y, z;

	xshift /= -oridim;
	yshift /= -oridim;
	zshift /= -oridim;
	if (ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY && ABS(zshift) < XMIPP_EQUAL_ACCURACY)
	{
		out = in;
		return;
	}

	long iniY(0), iniZ(0);

	if (YSIZE(in) > 1)
		iniY = YSIZE(in) / 2;

	if (ZSIZE(in) > 1)
		iniZ = ZSIZE(in) / 2;

	const long int zdim = ZSIZE(in);
	const long int ydim = YSIZE(in);
	const long int xdim = XSIZE(in);
	const bool use_omp = (zdim > 1 && NZYXSIZE(in) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = 0; k < zdim; k++)
	{
		const RFLOAT z = (RFLOAT)(k - iniZ);
		for (long int i = 0; i < ydim; i++)
		{
			const RFLOAT y = (RFLOAT)(i - iniY);
			const Complex *in_row = &DIRECT_A3D_ELEM(in, k, i, 0);
			Complex *out_row = &DIRECT_A3D_ELEM(out, k, i, 0);
			for (long int j = 0; j < xdim; j++)
			{
				const RFLOAT x = (RFLOAT)j;
				const RFLOAT dotp = 2 * PI * (x * xshift + y * yshift + z * zshift);
				RFLOAT a, b;
#ifdef RELION_SINGLE_PRECISION
				SINCOSF(dotp, &b, &a);
#else
				SINCOS(dotp, &b, &a);
#endif
				const RFLOAT c = in_row[j].real;
				const RFLOAT d = in_row[j].imag;
				const RFLOAT ac = a * c;
				const RFLOAT bd = b * d;
				const RFLOAT ab_cd = (a + b) * (c + d);
				out_row[j] = Complex(ac - bd, ab_cd - ac - bd);
			}
		}
	}
}

void getSpectrum(MultidimArray<RFLOAT> &Min,
				 MultidimArray<RFLOAT> &spectrum,
				 int spectrum_type)
{

	MultidimArray<Complex > Faux;
	int xsize = XSIZE(Min);
	// Takanori: The above line should be XSIZE(Min) / 2 + 1 but for compatibility reasons, I keep this as it is.
	Matrix1D<RFLOAT> f(3);
	MultidimArray<RFLOAT> count(xsize);
	FourierTransformer transformer;

	spectrum.initZeros(xsize);
	count.initZeros();
	transformer.FourierTransform(Min, Faux, false);
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux)
	{
		long int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		if (spectrum_type == AMPLITUDE_SPECTRUM)
			spectrum(idx) += abs(dAkij(Faux, k, i, j));
		else
			spectrum(idx) += norm(dAkij(Faux, k, i, j));
		count(idx) += 1.;
	}

	for (long int i = 0; i < xsize; i++)
		if (count(i) > 0.)
			spectrum(i) /= count(i);

}

void divideBySpectrum(MultidimArray<RFLOAT> &Min,
					  MultidimArray<RFLOAT> &spectrum,
					  bool leave_origin_intact)
{

	MultidimArray<RFLOAT> div_spec(spectrum);
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(spectrum)
	{
		if (ABS(dAi(spectrum,i)) > 0.)
			dAi(div_spec,i) = 1./dAi(spectrum,i);
		else
			dAi(div_spec,i) = 1.;
	}
	multiplyBySpectrum(Min,div_spec,leave_origin_intact);
}

void multiplyBySpectrum(MultidimArray<RFLOAT> &Min,
						MultidimArray<RFLOAT> &spectrum,
						bool leave_origin_intact)
{

	MultidimArray<Complex > Faux;
	Matrix1D<RFLOAT> f(3);
	MultidimArray<RFLOAT> lspectrum;
	FourierTransformer transformer;
	//RFLOAT dim3 = XSIZE(Min)*YSIZE(Min)*ZSIZE(Min);
	transformer.FourierTransform(Min, Faux, false);
	lspectrum=spectrum;
	if (leave_origin_intact)
		lspectrum(0)=1.;
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux)
	{
		long int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		dAkij(Faux, k, i, j) *=  lspectrum(idx);// * dim3;
	}
	transformer.inverseFourierTransform();

}


void whitenSpectrum(MultidimArray<RFLOAT> &Min,
					MultidimArray<RFLOAT> &Mout,
					int spectrum_type,
					bool leave_origin_intact)
{

	MultidimArray<RFLOAT> spectrum;
	getSpectrum(Min,spectrum,spectrum_type);
	Mout=Min;
	divideBySpectrum(Mout,spectrum,leave_origin_intact);

}

void adaptSpectrum(MultidimArray<RFLOAT> &Min,
				   MultidimArray<RFLOAT> &Mout,
				   const MultidimArray<RFLOAT> &spectrum_ref,
				   int spectrum_type,
				   bool leave_origin_intact)
{

	MultidimArray<RFLOAT> spectrum;
	getSpectrum(Min,spectrum,spectrum_type);
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(spectrum)
	{
		dAi(spectrum, i) = (dAi(spectrum, i) > 0.) ? dAi(spectrum_ref,i)/ dAi(spectrum, i) : 1.;
	}
	Mout=Min;
	multiplyBySpectrum(Mout,spectrum,leave_origin_intact);
}

/** Kullback-Leibler divergence */
RFLOAT getKullbackLeiblerDivergence(MultidimArray<Complex > &Fimg,
		MultidimArray<Complex > &Fref, MultidimArray<RFLOAT> &sigma2,
		MultidimArray<RFLOAT> &p_i, MultidimArray<RFLOAT> &q_i, int highshell, int lowshell )
{
	// First check dimensions are OK
	if (!Fimg.sameShape(Fref))
		REPORT_ERROR("getKullbackLeiblerDivergence ERROR: Fimg and Fref are not of the same shape.");

	if (highshell < 0)
		highshell = XSIZE(Fimg) - 1;
	if (lowshell < 0)
		lowshell = 0;

	if (highshell > XSIZE(sigma2))
		REPORT_ERROR("getKullbackLeiblerDivergence ERROR: highshell is larger than size of sigma2 array.");

	if (highshell < lowshell)
		REPORT_ERROR("getKullbackLeiblerDivergence ERROR: highshell is smaller than lowshell.");

	// Initialize the histogram
	MultidimArray<int> histogram;
	int histogram_size = 101;
	int histogram_origin = histogram_size / 2;
	RFLOAT sigma_max = 10.;
	RFLOAT histogram_factor = histogram_origin / sigma_max;
	histogram.initZeros(histogram_size);

	// This way this will work in both 2D and 3D
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
	{
		int ires = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
		if (ires >= lowshell && ires <= highshell)
		{
			// Use FT of masked image for noise estimation!
			RFLOAT diff_real = (DIRECT_A3D_ELEM(Fref, k, i, j)).real - (DIRECT_A3D_ELEM(Fimg, k, i, j)).real;
			RFLOAT diff_imag = (DIRECT_A3D_ELEM(Fref, k, i, j)).imag - (DIRECT_A3D_ELEM(Fimg, k, i, j)).imag;
			RFLOAT sigma = sqrt(DIRECT_A1D_ELEM(sigma2, ires));

			// Divide by standard deviation to normalise all the difference
			diff_real /= sigma;
			diff_imag /= sigma;

			// Histogram runs from -10 sigma to +10 sigma
			diff_real += sigma_max;
			diff_imag += sigma_max;

			// Make histogram on-the-fly;
			// Real part
			int ihis = ROUND(diff_real * histogram_factor);
			if (ihis < 0)
				ihis = 0;
			else if (ihis >= histogram_size)
				ihis = histogram_size - 1;
			histogram(ihis)++;
			// Imaginary part
			ihis = ROUND(diff_imag * histogram_factor);
			if (ihis < 0)
				ihis = 0;
			else if (ihis > histogram_size)
				ihis = histogram_size;
			histogram(ihis)++;

		}
	}

	// Normalise the histogram and the discretised analytical Gaussian
	RFLOAT norm = (RFLOAT)histogram.sum();
	RFLOAT gaussnorm = 0.;
	for (int i = 0; i < histogram_size; i++)
	{
		RFLOAT x = (RFLOAT)i / histogram_factor;
		gaussnorm += gaussian1D(x - sigma_max, 1. , 0.);
	}

	// Now calculate the actual Kullback-Leibler divergence
	RFLOAT kl_divergence = 0.;
	p_i.resize(histogram_size);
	q_i.resize(histogram_size);
	for (int i = 0; i < histogram_size; i++)
	{
		// Data distribution
		p_i(i) = (RFLOAT)histogram(i) / norm;
		// Theoretical distribution
		RFLOAT x = (RFLOAT)i / histogram_factor;
		q_i(i) = gaussian1D(x - sigma_max, 1. , 0.) / gaussnorm;

		if (p_i(i) > 0.)
			kl_divergence += p_i(i) * log (p_i(i) / q_i(i));
	}
	kl_divergence /= (RFLOAT)histogram_size;

	return kl_divergence;

}
void resizeMap(MultidimArray<RFLOAT > &img, int newsize)
{

	FourierTransformer transformer;
	MultidimArray<Complex > FT, FT2;
	transformer.FourierTransform(img, FT, false);
	windowFourierTransform(FT, FT2, newsize);
	if (img.getDim() == 2)
		img.resize(newsize, newsize);
	else if (img.getDim() == 3)
		img.resize(newsize, newsize, newsize);
	transformer.inverseFourierTransform(FT2, img);

}

void applyBFactorToMap(MultidimArray<Complex > &FT, int ori_size, RFLOAT bfactor, RFLOAT angpix)
{
	const long int zdim = ZSIZE(FT);
	const long int ydim = YSIZE(FT);
	const long int xdim = XSIZE(FT);
	const RFLOAT nyq = 1. / (angpix * 2.);
	const RFLOAT neg_bf_4 = -(bfactor / 4.);
	const bool use_omp = (zdim > 1 && NZYXSIZE(FT) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = 0; k < zdim; k++)
	{
		const long int kp = (k < xdim) ? k : (k - zdim);
		const long int kp2 = kp * kp;
		for (long int i = 0; i < ydim; i++)
		{
			const long int ip = (i < xdim) ? i : (i - ydim);
			const long int kip2 = kp2 + ip * ip;
			Complex *row = &DIRECT_A3D_ELEM(FT, k, i, 0);
			for (long int j = 0; j < xdim; j++)
			{
				const long int r2 = kip2 + j * j;
				const RFLOAT res = sqrt((RFLOAT)r2) / (ori_size * angpix);
				if (res <= nyq)
				{
					row[j] *= exp(neg_bf_4 * res * res);
				}
				else
				{
					row[j] = 0.;
				}
			}
		}
	}
}

void applyBFactorToMap(MultidimArray<RFLOAT > &img, RFLOAT bfactor, RFLOAT angpix)
{

	FourierTransformer transformer;
	MultidimArray<Complex > FT;
	transformer.FourierTransform(img, FT, false);
	applyBFactorToMap(FT, XSIZE(img), bfactor, angpix);
	transformer.inverseFourierTransform();
}



void LoGFilterMap(MultidimArray<Complex > &FT, int ori_size, RFLOAT sigma, RFLOAT angpix)
{

	// Calculate sigma in reciprocal pixels (input is in Angstroms) and pre-calculate its square
	// Factor of 1/2 because input is diameter, and filter uses radius
	RFLOAT isigma2 = (0.5 * ori_size * angpix) / sigma;
	isigma2 *= isigma2;

	// Gunn Pattern Recognition 32 (1999) 1463-1472
	// The Laplacian filter is: 1/(PI*sigma2)*(r^2/2*sigma2 - 1) * exp(-r^2/(2*sigma2))
	// and its Fourier Transform is: r^2 * exp(-0.5*r2/isigma2);
	// Then to normalise for different scales: divide by isigma2;
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
	{
		RFLOAT r2 = (RFLOAT)kp * (RFLOAT)kp + (RFLOAT)ip * (RFLOAT)ip + (RFLOAT)jp * (RFLOAT)jp;
		DIRECT_A3D_ELEM(FT, k, i, j) *= r2 * exp(-0.5*r2/isigma2) / isigma2;
	}

}

void LoGFilterMap(MultidimArray<RFLOAT > &img, RFLOAT sigma, RFLOAT angpix)
{
	FourierTransformer transformer;
	MultidimArray<Complex > FT;

	// Make this work for maps (or more likely 2D images) that have unequal X and Y dimensions
	img.setXmippOrigin();
	int my_xsize = XSIZE(img);
	int my_ysize = YSIZE(img);
	int my_size = (my_xsize != my_ysize) ? XMIPP_MAX(my_xsize, my_ysize) : my_xsize;
	if (my_xsize != my_ysize)
	{
		if (img.getDim() == 2)
		{
			int my_small_size = XMIPP_MIN(my_xsize, my_ysize);
			RFLOAT avg,stddev,minn,maxx;
			img.computeStats(avg,stddev,minn,maxx);
			img.window(FIRST_XMIPP_INDEX(my_size), FIRST_XMIPP_INDEX(my_size),
					   LAST_XMIPP_INDEX(my_size),  LAST_XMIPP_INDEX(my_size));
			if (my_small_size == my_xsize)
			{
				FOR_ALL_ELEMENTS_IN_ARRAY2D(img)
				{
					if (j <  FIRST_XMIPP_INDEX(my_small_size) || j >  LAST_XMIPP_INDEX(my_small_size))
						A2D_ELEM(img, i, j) = rnd_gaus(avg, stddev);
				}
			}
			else
			{
				FOR_ALL_ELEMENTS_IN_ARRAY2D(img)
				{
					if (i <  FIRST_XMIPP_INDEX(my_small_size) || i >  LAST_XMIPP_INDEX(my_small_size))
						A2D_ELEM(img, i, j) = rnd_gaus(avg, stddev);
				}

			}
		}
		else
		{
			REPORT_ERROR("lowPassFilterMap: filtering of non-cube maps is not implemented...");
		}
	}
	transformer.FourierTransform(img, FT, false);
	LoGFilterMap(FT, XSIZE(img), sigma, angpix);
	transformer.inverseFourierTransform();
	img.setXmippOrigin();
	if (my_xsize != my_ysize)
	{
		if (img.getDim() == 2)
		{
			img.window(FIRST_XMIPP_INDEX(my_ysize), FIRST_XMIPP_INDEX(my_xsize),
					   LAST_XMIPP_INDEX(my_ysize),	LAST_XMIPP_INDEX(my_xsize));
		}
		else
		{
			REPORT_ERROR("lowPassFilterMap: filtering of non-cube maps is not implemented...");
		}
	}


}

void lowPassFilterMap(MultidimArray<Complex > &FT, int ori_size,
		RFLOAT low_pass, RFLOAT angpix, int filter_edge_width, bool do_highpass_instead)
{

	// Which resolution shell is the filter?
	int ires_filter = ROUND((ori_size * angpix)/low_pass);
	int filter_edge_halfwidth = filter_edge_width / 2;

	// Soft-edge: from 1 shell less to one shell more:
	RFLOAT edge_low = XMIPP_MAX(0., (ires_filter - filter_edge_halfwidth) / (RFLOAT)ori_size); // in 1/pix
	RFLOAT edge_high = XMIPP_MIN(XSIZE(FT), (ires_filter + filter_edge_halfwidth) / (RFLOAT)ori_size); // in 1/pix
	RFLOAT edge_width = edge_high - edge_low;

	const long int zdim = ZSIZE(FT);
	const long int ydim = YSIZE(FT);
	const long int xdim = XSIZE(FT);

	// Upfront handling when edge_high < 0: every voxel has res >= 0 > edge_high (and >= edge_low == 0)
	if (edge_high < 0.)
	{
		if (!do_highpass_instead && NZYXSIZE(FT) > 0)
			std::memset(MULTIDIM_ARRAY(FT), 0, (size_t)NZYXSIZE(FT) * sizeof(Complex));
		return;
	}

	// Conservative squared-radius pruning bounds (relative + absolute safety margin for 0-ULP parity)
#ifdef RELION_SINGLE_PRECISION
	constexpr double kRelMargin = 1e-5;
	constexpr double kAbsMargin = 1e-5;
#else
	constexpr double kRelMargin = 1e-12;
	constexpr double kAbsMargin = 1e-9;
#endif
	const double hi_lim = std::max(0.0, (double)edge_high * (double)ori_size * (1.0 + kRelMargin) + kAbsMargin);
	const double lo_lim = std::max(0.0, (double)edge_low  * (double)ori_size * (1.0 - kRelMargin) - kAbsMargin);
	const double r2_hi_safe = hi_lim * hi_lim;
	const double r2_lo_safe = lo_lim * lo_lim;
	const bool use_omp = (zdim > 1 && NZYXSIZE(FT) > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	// Put a raised cosine from edge_low to edge_high
	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = 0; k < zdim; k++)
	{
		const long int kp = (k < xdim) ? k : (k - zdim);
		const double kp2 = (double)kp * (double)kp;
		if (kp2 > r2_hi_safe)
		{
			if (!do_highpass_instead)
				std::memset(&DIRECT_A3D_ELEM(FT, k, 0, 0), 0, (size_t)(ydim * xdim) * sizeof(Complex));
			continue;
		}
		for (long int i = 0; i < ydim; i++)
		{
			const long int ip = (i < xdim) ? i : (i - ydim);
			const double kip2 = kp2 + (double)ip * (double)ip;
			Complex *row = &DIRECT_A3D_ELEM(FT, k, i, 0);
			if (kip2 > r2_hi_safe)
			{
				if (!do_highpass_instead)
					std::memset(row, 0, (size_t)xdim * sizeof(Complex));
				continue;
			}
			for (long int j = 0; j < xdim; j++)
			{
				const double r2 = kip2 + (double)j * (double)j;
				if (r2 > r2_hi_safe)
				{
					if (!do_highpass_instead)
						std::memset(row + j, 0, (size_t)(xdim - j) * sizeof(Complex));
					break;
				}
				if (r2 < r2_lo_safe)
				{
					if (do_highpass_instead)
						row[j] = 0.;
					continue;
				}
				const RFLOAT res = sqrt((RFLOAT)r2) / ori_size;
				if (do_highpass_instead)
				{
					if (res < edge_low)
						row[j] = 0.;
					else if (res > edge_high)
						continue;
					else
						row[j] *= 0.5 - 0.5 * cos(PI * (res - edge_low) / edge_width);
				}
				else
				{
					if (res < edge_low)
						continue;
					else if (res > edge_high)
						row[j] = 0.;
					else
						row[j] *= 0.5 + 0.5 * cos(PI * (res - edge_low) / edge_width);
				}
			}
		}
	}
}
void lowPassFilterMap(MultidimArray<RFLOAT > &img, RFLOAT low_pass, RFLOAT angpix, int filter_edge_width)
{
	FourierTransformer transformer;
	MultidimArray<Complex > FT;

	// Make this work for maps (or more likely 2D images) that have unequal X and Y dimensions
	img.setXmippOrigin();
	int my_xsize = XSIZE(img);
	int my_ysize = YSIZE(img);
	int my_size = (my_xsize != my_ysize) ? XMIPP_MAX(my_xsize, my_ysize) : my_xsize;
	if (my_xsize != my_ysize)
	{
		if (img.getDim() == 2)
		{
			int my_small_size = XMIPP_MIN(my_xsize, my_ysize);
			RFLOAT avg,stddev,minn,maxx;
			img.computeStats(avg,stddev,minn,maxx);
			img.window(FIRST_XMIPP_INDEX(my_size), FIRST_XMIPP_INDEX(my_size),
					   LAST_XMIPP_INDEX(my_size),  LAST_XMIPP_INDEX(my_size));
			if (my_small_size == my_xsize)
			{
				FOR_ALL_ELEMENTS_IN_ARRAY2D(img)
				{
					if (j <  FIRST_XMIPP_INDEX(my_small_size) || j >  LAST_XMIPP_INDEX(my_small_size))
						A2D_ELEM(img, i, j) = rnd_gaus(avg, stddev);
				}
			}
			else
			{
				FOR_ALL_ELEMENTS_IN_ARRAY2D(img)
				{
					if (i <  FIRST_XMIPP_INDEX(my_small_size) || i >  LAST_XMIPP_INDEX(my_small_size))
						A2D_ELEM(img, i, j) = rnd_gaus(avg, stddev);
				}

			}
		}
		else
		{
			REPORT_ERROR("lowPassFilterMap: filtering of non-cube maps is not implemented...");
		}
	}
	transformer.FourierTransform(img, FT, false);
	lowPassFilterMap(FT, XSIZE(img), low_pass, angpix, filter_edge_width, false);
	transformer.inverseFourierTransform();
	img.setXmippOrigin();
	if (my_xsize != my_ysize)
	{
		if (img.getDim() == 2)
		{
			img.window(FIRST_XMIPP_INDEX(my_ysize), FIRST_XMIPP_INDEX(my_xsize),
					   LAST_XMIPP_INDEX(my_ysize),	LAST_XMIPP_INDEX(my_xsize));
		}
		else
		{
			REPORT_ERROR("lowPassFilterMap: filtering of non-cube maps is not implemented...");
		}
	}


}

void highPassFilterMap(MultidimArray<RFLOAT > &img, RFLOAT low_pass, RFLOAT angpix, int filter_edge_width)
{
	FourierTransformer transformer;
	MultidimArray<Complex > FT;
	transformer.FourierTransform(img, FT, false);
	lowPassFilterMap(FT, XSIZE(img), low_pass, angpix, filter_edge_width, true);
	transformer.inverseFourierTransform();
}

void directionalFilterMap(MultidimArray<Complex > &FT, int ori_size,
		RFLOAT low_pass, RFLOAT angpix, std::string axis, int filter_edge_width)
{


	// Which resolution shell is the filter?
	int ires_filter = ROUND((ori_size * angpix)/low_pass);
	int filter_edge_halfwidth = filter_edge_width / 2;

	// Soft-edge: from 1 shell less to one shell more:
	RFLOAT edge_low = XMIPP_MAX(0., (ires_filter - filter_edge_halfwidth) / (RFLOAT)ori_size); // in 1/pix
	RFLOAT edge_high = XMIPP_MIN(XSIZE(FT), (ires_filter + filter_edge_halfwidth) / (RFLOAT)ori_size); // in 1/pix
	RFLOAT edge_width = edge_high - edge_low;

	if (axis == "x" || axis == "X")
	{
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
		{

			RFLOAT r2 = (RFLOAT)jp * (RFLOAT)jp;
			RFLOAT res = sqrt((RFLOAT)r2)/ori_size; // get resolution in 1/pixel

			if (res < edge_low)
				continue;
			else if (res > edge_high)
				DIRECT_A3D_ELEM(FT, k, i, j) = 0.;
			else
				DIRECT_A3D_ELEM(FT, k, i, j) *= 0.5 + 0.5 * cos( PI * (res-edge_low)/edge_width);
		}
	}
	else if (axis == "y" || axis == "Y")
	{

		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
		{

			RFLOAT r2 = (RFLOAT)ip * (RFLOAT)ip;
			RFLOAT res = sqrt((RFLOAT)r2)/ori_size; // get resolution in 1/pixel

			if (res < edge_low)
				continue;
			else if (res > edge_high)
				DIRECT_A3D_ELEM(FT, k, i, j) = 0.;
			else
				DIRECT_A3D_ELEM(FT, k, i, j) *= 0.5 + 0.5 * cos( PI * (res-edge_low)/edge_width);
		}
	}
	else if  (axis == "z" || axis == "Z")
	{
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(FT)
		{

			RFLOAT r2 = (RFLOAT)kp * (RFLOAT)kp;
			RFLOAT res = sqrt((RFLOAT)r2)/ori_size; // get resolution in 1/pixel

			if (res < edge_low)
				continue;
			else if (res > edge_high)
				DIRECT_A3D_ELEM(FT, k, i, j) = 0.;
			else
				DIRECT_A3D_ELEM(FT, k, i, j) *= 0.5 + 0.5 * cos( PI * (res-edge_low)/edge_width);
		}
	}


}

void directionalFilterMap(MultidimArray<RFLOAT > &img, RFLOAT low_pass, RFLOAT angpix, std::string axis, int filter_edge_width)
{
	FourierTransformer transformer;
	MultidimArray<Complex > FT;

	// Make this work for maps (or more likely 2D images) that have unequal X and Y dimensions
	img.setXmippOrigin();
	int my_xsize = XSIZE(img);
	int my_ysize = YSIZE(img);
	int my_size = (my_xsize != my_ysize) ? XMIPP_MAX(my_xsize, my_ysize) : my_xsize;
	if (my_xsize != my_ysize)
	{
		if (img.getDim() == 2)
		{
			int my_small_size = XMIPP_MIN(my_xsize, my_ysize);
			RFLOAT avg,stddev,minn,maxx;
			img.computeStats(avg,stddev,minn,maxx);
			img.window(FIRST_XMIPP_INDEX(my_size), FIRST_XMIPP_INDEX(my_size),
					   LAST_XMIPP_INDEX(my_size),  LAST_XMIPP_INDEX(my_size));
			if (my_small_size == my_xsize)
			{
				FOR_ALL_ELEMENTS_IN_ARRAY2D(img)
				{
					if (j <  FIRST_XMIPP_INDEX(my_small_size) || j >  LAST_XMIPP_INDEX(my_small_size))
						A2D_ELEM(img, i, j) = rnd_gaus(avg, stddev);
				}
			}
			else
			{
				FOR_ALL_ELEMENTS_IN_ARRAY2D(img)
				{
					if (i <  FIRST_XMIPP_INDEX(my_small_size) || i >  LAST_XMIPP_INDEX(my_small_size))
						A2D_ELEM(img, i, j) = rnd_gaus(avg, stddev);
				}

			}
		}
		else
		{
			REPORT_ERROR("lowPassFilterMap: filtering of non-cube maps is not implemented...");
		}
	}
	transformer.FourierTransform(img, FT, false);
	directionalFilterMap(FT, XSIZE(img), low_pass, angpix, axis, filter_edge_width);
	transformer.inverseFourierTransform();
	img.setXmippOrigin();
	if (my_xsize != my_ysize)
	{
		if (img.getDim() == 2)
		{
			img.window(FIRST_XMIPP_INDEX(my_ysize), FIRST_XMIPP_INDEX(my_xsize),
					   LAST_XMIPP_INDEX(my_ysize),	LAST_XMIPP_INDEX(my_xsize));
		}
		else
		{
			REPORT_ERROR("lowPassFilterMap: filtering of non-cube maps is not implemented...");
		}
	}

}


void applyBeamTilt(const MultidimArray<Complex > &Fin, MultidimArray<Complex > &Fout, RFLOAT beamtilt_x, RFLOAT beamtilt_y,
		RFLOAT wavelength, RFLOAT Cs, RFLOAT angpix, int ori_size)
{

	Fout = Fin;
	selfApplyBeamTilt(Fout, beamtilt_x, beamtilt_y, wavelength, Cs, angpix, ori_size);
}

void selfApplyBeamTilt(MultidimArray<Complex > &Fimg, RFLOAT beamtilt_x, RFLOAT beamtilt_y,
		RFLOAT wavelength, RFLOAT Cs, RFLOAT angpix, int ori_size)
{
	if (Fimg.getDim() != 2)
		REPORT_ERROR("applyBeamTilt can only be done on 2D Fourier Transforms!");

	RFLOAT boxsize = angpix * ori_size;
	RFLOAT factor = DEG2RAD(0.360 * Cs * 10000000 * wavelength * wavelength / (boxsize * boxsize * boxsize));
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(Fimg)
	{
		RFLOAT delta_rad = factor * (ip * ip + jp * jp) * (ip * beamtilt_y + jp * beamtilt_x);
		RFLOAT s, c;
#ifdef RELION_SINGLE_PRECISION
		SINCOSF(delta_rad, &s, &c);
#else
		SINCOS(delta_rad, &s, &c);
#endif
		RFLOAT realval = DIRECT_A2D_ELEM(Fimg, i, j).real;
		RFLOAT imagval = DIRECT_A2D_ELEM(Fimg, i, j).imag;
		DIRECT_A2D_ELEM(Fimg, i, j) = Complex(realval * c - imagval * s, realval * s + imagval * c);
	}
}

void selfApplyBeamTilt(MultidimArray<Complex > &Fimg,
		RFLOAT beamtilt_x, RFLOAT beamtilt_y,
		RFLOAT beamtilt_xx, RFLOAT beamtilt_xy, RFLOAT beamtilt_yy,
		RFLOAT wavelength, RFLOAT Cs, RFLOAT angpix, int ori_size)
{
	if (Fimg.getDim() != 2)
		REPORT_ERROR("applyBeamTilt can only be done on 2D Fourier Transforms!");

	RFLOAT boxsize = angpix * ori_size;
	RFLOAT factor = DEG2RAD(0.360 * Cs * 10000000 * wavelength * wavelength / (boxsize * boxsize * boxsize));

	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(Fimg)
	{
		RFLOAT q = beamtilt_xx * jp * jp + 2.0 * beamtilt_xy * ip * jp + beamtilt_yy * ip * ip;
		RFLOAT delta_rad = factor * q * (ip * beamtilt_y + jp * beamtilt_x);
		RFLOAT s, c;
#ifdef RELION_SINGLE_PRECISION
		SINCOSF(delta_rad, &s, &c);
#else
		SINCOS(delta_rad, &s, &c);
#endif
		RFLOAT realval = DIRECT_A2D_ELEM(Fimg, i, j).real;
		RFLOAT imagval = DIRECT_A2D_ELEM(Fimg, i, j).imag;
		DIRECT_A2D_ELEM(Fimg, i, j) = Complex(realval * c - imagval * s, realval * s + imagval * c);
	}
}

void padAndFloat2DMap(const MultidimArray<RFLOAT > &v, MultidimArray<RFLOAT> &out, int factor)
{
	long int Xdim, Ydim, Zdim, Ndim, XYdim;
	RFLOAT bg_val, bg_pix, bd_val, bd_pix;

	out.clear();

	// Check dimensions
	v.getDimensions(Xdim, Ydim, Zdim, Ndim);
	if ( (Zdim > 1) || (Ndim > 1) )
		REPORT_ERROR("fftw.cpp::padAndFloat2DMap(): ERROR MultidimArray should be 2D.");
	if (Xdim * Ydim <= 16)
		REPORT_ERROR("fftw.cpp::padAndFloat2DMap(): ERROR MultidimArray is too small.");
	if (factor <= 1)
		REPORT_ERROR("fftw.cpp::padAndFloat2DMap(): ERROR Padding factor should be larger than 1.");

	// Calculate background and border values
	bg_val = bg_pix = bd_val = bd_pix = 0.;
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(v)
	{
		bg_val += DIRECT_A2D_ELEM(v, i, j);
		bg_pix += 1.;
		if ( (i == 0) || (j == 0) || (i == (YSIZE(v) - 1)) || (j == (XSIZE(v) - 1)) )
		{
			bd_val += DIRECT_A2D_ELEM(v, i, j);
			bd_pix += 1.;
		}
	}
	if ( (bg_pix < 1.) || (bd_pix < 1.) )
		REPORT_ERROR("fftw.cpp::padAndFloat2DMap(): ERROR MultidimArray is too small.");
	bg_val /= bg_pix;
	bd_val /= bd_pix;
	// DEBUG
	//std::cout << "bg_val = " << bg_val << ", bg_pix = " << bg_pix << std::endl;
	//std::cout << "bd_val = " << bd_val << ", bd_pix = " << bd_pix << std::endl;

	// Pad and float output MultidimArray (2x original size by default)
	XYdim = (Xdim > Ydim) ? (Xdim * factor) : (Ydim * factor);
	out.resize(XYdim, XYdim);
	out.initConstant(bd_val - bg_val);
	out.setXmippOrigin();
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(v)
	{
		A2D_ELEM(out, i + FIRST_XMIPP_INDEX(YSIZE(v)), j + FIRST_XMIPP_INDEX(XSIZE(v))) = DIRECT_A2D_ELEM(v, i, j) - bg_val;
	}
}

void amplitudeOrPhaseMap(const MultidimArray<RFLOAT > &v, MultidimArray<RFLOAT > &amp, int output_map_type)
{
	long int XYdim, maxr2;
	RFLOAT val;
	FourierTransformer transformer;
	MultidimArray<Complex > Faux;
	MultidimArray<RFLOAT > out;

	transformer.clear();
	Faux.clear();
	out.clear();

	// Pad and float
	padAndFloat2DMap(v, out);
	if ( (XSIZE(out) != YSIZE(out)) || (ZSIZE(out) > 1) || (NSIZE(out) > 1) )
		REPORT_ERROR("fftw.cpp::amplitudeOrPhaseMap(): ERROR MultidimArray should be 2D square.");
	XYdim = XSIZE(out);

	// Fourier Transform
	transformer.FourierTransform(out, Faux, false); // TODO: false???
	CenterFFTbySign(Faux);

	// Write to output files
	out.setXmippOrigin();
	out.initZeros(XYdim, XYdim);
	maxr2 = (XYdim - 1) * (XYdim - 1) / 4;
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(Faux)
	{
		if ( (ip > STARTINGY(out)) && (ip < FINISHINGY(out))
				&& (jp > STARTINGX(out)) && (jp < FINISHINGX(out))
				&& ((ip * ip + jp * jp) < maxr2) )
		{
			if (output_map_type == AMPLITUDE_MAP)
				val = FFTW2D_ELEM(Faux, ip, jp).abs();
			else if (output_map_type == PHASE_MAP)
				val = (180.) * (FFTW2D_ELEM(Faux, ip, jp).arg()) / PI;
			else
				REPORT_ERROR("fftw.cpp::amplitudeOrPhaseMap(): ERROR Unknown type of output map.");

			A2D_ELEM(out, -ip, -jp) = A2D_ELEM(out, ip, jp) = val;
		}
	}
	A2D_ELEM(out, 0, 0) = 0.;
	amp.clear();
	amp = out;
}

void helicalLayerLineProfile(const MultidimArray<RFLOAT > &v, std::string title, std::string fn_eps)
{
	long int XYdim, maxr2;
	FourierTransformer transformer;
	MultidimArray<Complex > Faux;
	MultidimArray<RFLOAT > out;
	std::vector<RFLOAT > ampl_list, ampr_list, nr_pix_list;

	transformer.clear();
	Faux.clear();
	out.clear();

	// TODO: DO I NEED TO ROTATE THE ORIGINAL MULTIDINARRAY BY 90 DEGREES ?

	// Pad and float
	padAndFloat2DMap(v, out);
	if ( (XSIZE(out) != YSIZE(out)) || (ZSIZE(out) > 1) || (NSIZE(out) > 1) )
		REPORT_ERROR("fftw.cpp::helicalLayerLineProfile(): ERROR MultidimArray should be 2D square.");
	XYdim = XSIZE(out);

	// Fourier Transform
	transformer.FourierTransform(out, Faux, false); // TODO: false???
	CenterFFTbySign(Faux);

	// Statistics
	out.setXmippOrigin();
	maxr2 = (XYdim - 1) * (XYdim - 1) / 4;
	ampl_list.resize(XSIZE(Faux) + 2);
	ampr_list.resize(XSIZE(Faux) + 2);
	nr_pix_list.resize(XSIZE(Faux) + 2);
	for (int ii = 0; ii < ampl_list.size(); ii++)
		ampl_list[ii] = ampr_list[ii] = nr_pix_list[ii] = 0.;

	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(Faux)
	{
		if ( ((ip * ip + jp * jp) < maxr2) && (ip > 0) )
		{
			nr_pix_list[jp] += 1.;
			ampl_list[jp] += FFTW2D_ELEM(Faux, ip, jp).abs();
			ampr_list[jp] += FFTW2D_ELEM(Faux, -ip, jp).abs();
		}
	}
	CDataSet dataSetAmpl, dataSetAmpr;
	RFLOAT linewidth = 1.0;
	std::string figTitle = "Helical Layer Line Profile - " + title;
	std::string yTitle = "Reciprocal pixels (padded box size = " + integerToString(XYdim) + ")";
	for (int ii = 0; ii < (3 * ampl_list.size() / 4 + 1); ii++)
	{
		if (nr_pix_list[ii] < 1.)
			break; // TODO: IS THIS CORRECT?
		dataSetAmpl.AddDataPoint(CDataPoint(ii, log(ampl_list[ii] / nr_pix_list[ii])));
		dataSetAmpr.AddDataPoint(CDataPoint(ii, log(ampr_list[ii] / nr_pix_list[ii])));
	}
	dataSetAmpl.SetDrawMarker(false);
	dataSetAmpl.SetLineWidth(linewidth);
	dataSetAmpl.SetDatasetColor(1., 0., 0.);
	dataSetAmpl.SetDatasetTitle("ln(amplitudes) (left)");
	dataSetAmpr.SetDrawMarker(false);
	dataSetAmpr.SetLineWidth(linewidth);
	dataSetAmpr.SetDatasetColor(0., 1., 0.);
	dataSetAmpr.SetDatasetTitle("ln(amplitudes) (right)");
	CPlot2D *plot2D = new CPlot2D(figTitle);
	plot2D->SetXAxisSize(600);
	plot2D->SetYAxisSize(400);
	plot2D->SetXAxisTitle(yTitle);
	plot2D->SetYAxisTitle("ln(amplitudes)");
	plot2D->AddDataSet(dataSetAmpl);
	plot2D->AddDataSet(dataSetAmpr);
	plot2D->OutputPostScriptPlot(fn_eps);
	delete plot2D;
}

void generateBinaryHelicalFourierMask(MultidimArray<RFLOAT> &mask, std::vector<RFLOAT> exclude_begin, std::vector<RFLOAT> exclude_end, RFLOAT angpix)
{
	if (exclude_begin.size() != exclude_end.size()) REPORT_ERROR("BUG: generateHelicalFourierMask: provide start-end resolutions for each shell.");

	mask.initConstant(1.);

	bool is_2d = (mask.getDim() == 2);
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(mask)
	{
		RFLOAT res;
		if (is_2d) res = (jp == 0) ? 999. : YSIZE(mask) * angpix / fabs(jp); // helical axis along X-axis, so only jp matters!
		else res = (kp == 0) ? 999. : ZSIZE(mask) * angpix / fabs(kp); // helical axis along Z-axis, so only kp matters!

		for (int ishell = 0; ishell < exclude_begin.size(); ishell++)
		{
			if (res <= exclude_begin[ishell] && res >= exclude_end[ishell]) DIRECT_A3D_ELEM(mask, k, i, j) = 0.;
		}
	}

}
