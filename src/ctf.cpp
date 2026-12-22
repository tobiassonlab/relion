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
 * Authors:     Carlos Oscar S. Sorzano (coss@cnb.csic.es)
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
 *  All comments concerning this program package may be sent to the
 *  e-mail address 'xmipp@cnb.csic.es'
 ***************************************************************************/

#include "src/ctf.h"
#include "src/args.h"
#include "src/fftw.h"
#include "src/metadata_table.h"
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/gravis/t2Matrix.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

using namespace gravis;

namespace
{

void *allocAligned64(size_t bytes)
{
	void *ptr = nullptr;
	const size_t sz = (bytes > 0) ? bytes : 64;
	if (posix_memalign(&ptr, 64, sz) != 0)
		return nullptr;
	return ptr;
}

// Process-lifetime mutex-protected cache of 1-threaded, 64-byte-aligned 2D FFTW plans
// for CTF::getFftwImage(do_ctf_padding=true). Intentionally immortal so process exit
// never invokes OpenMP or fftw_destroy_plan after fftw_cleanup_threads().
class CtfPadPlanCache
{
public:
#ifdef RELION_SINGLE_PRECISION
	using PlanT = fftwf_plan;
#else
	using PlanT = fftw_plan;
#endif
	struct PlanPair
	{
		PlanT fwd = nullptr;
		PlanT bwd = nullptr;
	};

	PlanPair get(int pdim, int odim)
	{
		const std::pair<int, int> key(pdim, odim);
		std::lock_guard<std::mutex> lock(mtx_);
		auto it = plans_.find(key);
		if (it != plans_.end())
			return it->second;

		const size_t pad_real_sz = static_cast<size_t>(pdim) * static_cast<size_t>(pdim);
		const size_t pad_ft_sz   = static_cast<size_t>(pdim) * static_cast<size_t>(pdim / 2 + 1);
		const size_t out_ft_sz   = static_cast<size_t>(odim) * static_cast<size_t>(odim / 2 + 1);
		const size_t out_real_sz = static_cast<size_t>(odim) * static_cast<size_t>(odim);

		RFLOAT  *dr_pad = static_cast<RFLOAT *>(allocAligned64(pad_real_sz * sizeof(RFLOAT)));
		Complex *dc_pad = static_cast<Complex *>(allocAligned64(pad_ft_sz * sizeof(Complex)));
		Complex *dc_out = static_cast<Complex *>(allocAligned64(out_ft_sz * sizeof(Complex)));
		RFLOAT  *dr_out = static_cast<RFLOAT *>(allocAligned64(out_real_sz * sizeof(RFLOAT)));

		if (!dr_pad || !dc_pad || !dc_out || !dr_out)
		{
			std::free(dr_pad);
			std::free(dc_pad);
			std::free(dc_out);
			std::free(dr_out);
			REPORT_ERROR("CtfPadPlanCache: failed to allocate aligned FFTW planning buffers.");
		}

		PlanPair pair;
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			const int savedThreads = FourierTransformer::getFftwPlanThreads();
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			if (savedThreads != 1)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(1);
#else
				fftw_plan_with_nthreads(1);
#endif
			}
#endif
#ifdef RELION_SINGLE_PRECISION
			pair.fwd = fftwf_plan_dft_r2c_2d(pdim, pdim, dr_pad, reinterpret_cast<fftwf_complex *>(dc_pad), FFTW_ESTIMATE);
			pair.bwd = fftwf_plan_dft_c2r_2d(odim, odim, reinterpret_cast<fftwf_complex *>(dc_out), dr_out, FFTW_ESTIMATE);
#else
			pair.fwd = fftw_plan_dft_r2c_2d(pdim, pdim, dr_pad, reinterpret_cast<fftw_complex *>(dc_pad), FFTW_ESTIMATE);
			pair.bwd = fftw_plan_dft_c2r_2d(odim, odim, reinterpret_cast<fftw_complex *>(dc_out), dr_out, FFTW_ESTIMATE);
#endif
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			if (savedThreads != 1)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(savedThreads);
#else
				fftw_plan_with_nthreads(savedThreads);
#endif
			}
#endif
			if (!pair.fwd || !pair.bwd)
			{
#ifdef RELION_SINGLE_PRECISION
				if (pair.fwd) { fftwf_destroy_plan(pair.fwd); pair.fwd = nullptr; }
				if (pair.bwd) { fftwf_destroy_plan(pair.bwd); pair.bwd = nullptr; }
#else
				if (pair.fwd) { fftw_destroy_plan(pair.fwd); pair.fwd = nullptr; }
				if (pair.bwd) { fftw_destroy_plan(pair.bwd); pair.bwd = nullptr; }
#endif
			}
		}

		std::free(dr_pad);
		std::free(dc_pad);
		std::free(dc_out);
		std::free(dr_out);

		if (!pair.fwd || !pair.bwd)
			REPORT_ERROR("CtfPadPlanCache: failed to create FFTW plans.");

		plans_[key] = pair;
		return pair;
	}

private:
	std::mutex mtx_;
	std::map<std::pair<int, int>, PlanPair> plans_;
};

// CPU-SA3: Thread-safe precomputed (-0.5 / d0(u^2)) LUT cache for CTF::getFftwImage dose damping.
// Eliminates per-pixel pow(u2, -0.8325) across STA Mode A tilt series.
struct CtfDoseDampLutKey
{
	int rydim;
	int rxdim;
	int orixdim;
	int oriydim;
	int y_cutoff; // (rydim/2 + 1) for hasEvenZernike, rxdim for standard FFTW indexing
	uint64_t angpix_bits;

	bool operator<(const CtfDoseDampLutKey &o) const
	{
		if (rydim != o.rydim) return rydim < o.rydim;
		if (rxdim != o.rxdim) return rxdim < o.rxdim;
		if (orixdim != o.orixdim) return orixdim < o.orixdim;
		if (oriydim != o.oriydim) return oriydim < o.oriydim;
		if (y_cutoff != o.y_cutoff) return y_cutoff < o.y_cutoff;
		return angpix_bits < o.angpix_bits;
	}
	bool operator==(const CtfDoseDampLutKey &o) const
	{
		return rydim == o.rydim && rxdim == o.rxdim &&
		       orixdim == o.orixdim && oriydim == o.oriydim &&
		       y_cutoff == o.y_cutoff && angpix_bits == o.angpix_bits;
	}
};

class CtfDoseDampLutCache
{
public:
	static CtfDoseDampLutCache &instance()
	{
		static CtfDoseDampLutCache *cache = new CtfDoseDampLutCache();
		return *cache;
	}

	std::shared_ptr<const std::vector<RFLOAT> > getOrBuild(
			int rydim, int rxdim, int orixdim, int oriydim, int y_cutoff, RFLOAT angpix)
	{
		uint64_t ap_bits = 0;
		const double ap_d = (double)angpix;
		std::memcpy(&ap_bits, &ap_d, sizeof(uint64_t));
		const CtfDoseDampLutKey key{rydim, rxdim, orixdim, oriydim, y_cutoff, ap_bits};

		// Fast lock-free thread-local 1-entry hot cache
		thread_local bool tl_valid = false;
		thread_local CtfDoseDampLutKey tl_key{};
		thread_local std::shared_ptr<const std::vector<RFLOAT> > tl_val;
		if (tl_valid && tl_key == key && tl_val)
			return tl_val;

		{
			std::lock_guard<std::mutex> lock(mtx_);
			auto it = cache_.find(key);
			if (it != cache_.end())
			{
				tl_valid = true;
				tl_key = key;
				tl_val = it->second;
				return it->second;
			}
		}

		// Build outside mutex so concurrent threads do not stall on cache miss
		const RFLOAT inv_xs = (RFLOAT)1.0 / ((RFLOAT)orixdim * angpix);
		const RFLOAT inv_ys = (RFLOAT)1.0 / ((RFLOAT)oriydim * angpix);
		auto lut = std::make_shared<std::vector<RFLOAT> >((size_t)rydim * (size_t)rxdim);
		RFLOAT *dst = lut->data();
		for (int i = 0; i < rydim; i++)
		{
			const RFLOAT y = (i < y_cutoff) ? ((RFLOAT)i * inv_ys) : ((RFLOAT)(i - rydim) * inv_ys);
			const RFLOAT y2 = y * y;
			RFLOAT *row = dst + (size_t)i * (size_t)rxdim;
			for (int j = 0; j < rxdim; j++)
			{
				const RFLOAT x = (RFLOAT)j * inv_xs;
				const RFLOAT u2 = x * x + y2;
				if (u2 > (RFLOAT)0.0)
				{
					const RFLOAT d0 = (RFLOAT)0.245 * pow(u2, (RFLOAT)-0.8325) + (RFLOAT)2.81;
					row[j] = (RFLOAT)-0.5 / d0;
				}
				else
				{
					row[j] = (RFLOAT)0.0;
				}
			}
		}

		std::shared_ptr<const std::vector<RFLOAT> > res = lut;
		{
			std::lock_guard<std::mutex> lock(mtx_);
			if (cache_.size() >= 32)
				cache_.clear();
			auto ins = cache_.emplace(key, res);
			res = ins.first->second;
		}
		tl_valid = true;
		tl_key = key;
		tl_val = res;
		return res;
	}

	size_t size() const
	{
		std::lock_guard<std::mutex> lock(mtx_);
		return cache_.size();
	}

private:
	mutable std::mutex mtx_;
	std::map<CtfDoseDampLutKey, std::shared_ptr<const std::vector<RFLOAT> > > cache_;
};

inline int ctfPrepMode()
{
	const char *sp = std::getenv("RELION_STOCK_PARITY");
	if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
		return 0;
	const char *p = std::getenv("RELION_CPU_SKIP_ALIGN_PREP");
	if (p == nullptr || p[0] == '\0')
		return 1;
	const int m = std::atoi(p);
	return (m < 0) ? 0 : ((m > 2) ? 2 : m);
}

CtfPadPlanCache &getCtfPadPlanCache()
{
	static CtfPadPlanCache *cache = new CtfPadPlanCache();
	return *cache;
}

// Thread-local 64-byte-aligned scratch workspace for CTF::getFftwImage(do_ctf_padding=true).
// Destructor ONLY frees aligned scratch memory with zero OpenMP or FFTW calls.
struct CtfPadFftWorkspace
{
	int pad_dim = 0;
	int out_dim = 0;
	MultidimArray<RFLOAT> Fctf;
	RFLOAT *d_pad_real = nullptr;
	Complex *d_pad_ft = nullptr;
	Complex *d_out_ft = nullptr;
	RFLOAT *d_out_real = nullptr;
	CtfPadPlanCache::PlanPair plans;

	~CtfPadFftWorkspace()
	{
		release();
	}

	void release()
	{
		if (d_pad_real != nullptr) { std::free(d_pad_real); d_pad_real = nullptr; }
		if (d_pad_ft != nullptr)   { std::free(d_pad_ft);   d_pad_ft = nullptr; }
		if (d_out_ft != nullptr)   { std::free(d_out_ft);   d_out_ft = nullptr; }
		if (d_out_real != nullptr) { std::free(d_out_real); d_out_real = nullptr; }
		plans.fwd = nullptr;
		plans.bwd = nullptr;
		pad_dim = 0;
		out_dim = 0;
	}

	void ensure(int pdim, int odim)
	{
		if (pad_dim == pdim && out_dim == odim && plans.fwd != nullptr && plans.bwd != nullptr)
			return;
		release();

		const size_t pad_real_sz = static_cast<size_t>(pdim) * static_cast<size_t>(pdim);
		const size_t pad_ft_sz   = static_cast<size_t>(pdim) * static_cast<size_t>(pdim / 2 + 1);
		const size_t out_ft_sz   = static_cast<size_t>(odim) * static_cast<size_t>(odim / 2 + 1);
		const size_t out_real_sz = static_cast<size_t>(odim) * static_cast<size_t>(odim);

		d_pad_real = static_cast<RFLOAT *>(allocAligned64(pad_real_sz * sizeof(RFLOAT)));
		d_pad_ft   = static_cast<Complex *>(allocAligned64(pad_ft_sz * sizeof(Complex)));
		d_out_ft   = static_cast<Complex *>(allocAligned64(out_ft_sz * sizeof(Complex)));
		d_out_real = static_cast<RFLOAT *>(allocAligned64(out_real_sz * sizeof(RFLOAT)));
		if (!d_pad_real || !d_pad_ft || !d_out_ft || !d_out_real)
		{
			release();
			REPORT_ERROR("CtfPadFftWorkspace: failed to allocate aligned FFTW buffers.");
		}

		plans = getCtfPadPlanCache().get(pdim, odim);
		pad_dim = pdim;
		out_dim = odim;
	}
};

} // anonymous namespace

/* Read -------------------------------------------------------------------- */
void CTF::readByGroup(const MetaDataTable &partMdt, ObservationModel* obs, long int particle)
{
	opticsGroup = 0;

	if (obs != 0)
	{
		partMdt.getValue(EMDL_IMAGE_OPTICS_GROUP, opticsGroup, particle);
	}

	opticsGroup--;

	readValue(EMDL_CTF_VOLTAGE,       kV,              200,     particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_DEFOCUSU,      DeltafU,         0,       particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_DEFOCUSV,      DeltafV,         DeltafU, particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_DEFOCUS_ANGLE, azimuthal_angle, 0,       particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_CS,            Cs,              0,       particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_BFACTOR,       Bfac,            0,       particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_SCALEFACTOR,   scale,           1,       particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_Q0,            Q0,              0,       particle, opticsGroup, partMdt, obs);
	readValue(EMDL_CTF_PHASESHIFT,    phase_shift,     0,       particle, opticsGroup, partMdt, obs);

	initialise();

	obsModel = obs;
}

void CTF::readValue(EMDLabel label, RFLOAT& dest, RFLOAT defaultVal, long int particle, int opticsGroup,
                    const MetaDataTable& partMdt, const ObservationModel* obs)
{
	if (!partMdt.getValue(label, dest, particle))
	{
		if (opticsGroup < 0 || !obs->opticsMdt.getValue(label, dest, opticsGroup))
		{
			dest = defaultVal;
		}
	}
}

void CTF::read(const MetaDataTable &MD1, const MetaDataTable &MD2, long int objectID)
{
	if (!MD1.getValue(EMDL_CTF_VOLTAGE, kV, objectID))
		if (!MD2.getValue(EMDL_CTF_VOLTAGE, kV, objectID))
			kV = 200;

	if (!MD1.getValue(EMDL_CTF_DEFOCUSU, DeltafU, objectID))
		if (!MD2.getValue(EMDL_CTF_DEFOCUSU, DeltafU, objectID))
			DeltafU = 0;

	if (!MD1.getValue(EMDL_CTF_DEFOCUSV, DeltafV, objectID))
		if (!MD2.getValue(EMDL_CTF_DEFOCUSV, DeltafV, objectID))
			DeltafV = DeltafU;

	if (!MD1.getValue(EMDL_CTF_DEFOCUS_ANGLE, azimuthal_angle, objectID))
		if (!MD2.getValue(EMDL_CTF_DEFOCUS_ANGLE, azimuthal_angle, objectID))
			azimuthal_angle = 0;

	if (!MD1.getValue(EMDL_CTF_CS, Cs, objectID))
		if (!MD2.getValue(EMDL_CTF_CS, Cs, objectID))
			Cs = 0;

	if (!MD1.getValue(EMDL_CTF_BFACTOR, Bfac, objectID))
		if (!MD2.getValue(EMDL_CTF_BFACTOR, Bfac, objectID))
			Bfac = 0;

	if (!MD1.getValue(EMDL_CTF_SCALEFACTOR, scale, objectID))
		if (!MD2.getValue(EMDL_CTF_SCALEFACTOR, scale, objectID))
			scale = 1;

	if (!MD1.getValue(EMDL_CTF_Q0, Q0, objectID))
		if (!MD2.getValue(EMDL_CTF_Q0, Q0, objectID))
			Q0 = 0;

	if (!MD1.getValue(EMDL_CTF_PHASESHIFT, phase_shift, objectID))
		if (!MD2.getValue(EMDL_CTF_PHASESHIFT, phase_shift, objectID))
			phase_shift = 0;

	initialise();
}

void CTF::setValues(RFLOAT _defU, RFLOAT _defV, RFLOAT _defAng, RFLOAT _voltage,
                    RFLOAT _Cs, RFLOAT _Q0, RFLOAT _Bfac, RFLOAT _scale, RFLOAT _phase_shift, RFLOAT _dose)
{
	kV              = _voltage;
	DeltafU         = _defU;
	DeltafV         = _defV;
	azimuthal_angle = _defAng;
	Cs              = _Cs;
	Bfac            = _Bfac;
	scale           = _scale;
	Q0              = _Q0;
	phase_shift     = _phase_shift;
    dose            = _dose;

	initialise();
}

void CTF::setValuesByGroup(ObservationModel *obs, int _opticsGroup,
                           RFLOAT _defU, RFLOAT _defV, RFLOAT _defAng,
                           RFLOAT _Bfac, RFLOAT _scale, RFLOAT _phase_shift, RFLOAT _dose)
{
	opticsGroup     = _opticsGroup;

	DeltafU         = _defU;
	DeltafV         = _defV;
	azimuthal_angle = _defAng;

	Bfac            = _Bfac;
	scale           = _scale;
	phase_shift     = _phase_shift;
    dose            = _dose;

	if (!obs->opticsMdt.getValue(EMDL_CTF_VOLTAGE, kV, opticsGroup))
        REPORT_ERROR("ERROR: no rlnVoltage label was found in the CTF parameters");
	if (!obs->opticsMdt.getValue(EMDL_CTF_CS, Cs, opticsGroup))
        REPORT_ERROR("ERROR: no rlnSphericalAberration label was found in the CTF parameters");
	if (!obs->opticsMdt.getValue(EMDL_CTF_Q0, Q0, opticsGroup))
        REPORT_ERROR("ERROR: no rlnAmplitudeContrast label was found in the CTF parameters");

	initialise();

	obsModel = obs;
}

/* Read from 1 MetaDataTable ----------------------------------------------- */
void CTF::read(const MetaDataTable &MD)
{
	MetaDataTable MDempty;
	MDempty.addObject(); // add one empty object
	read(MD, MDempty);
}

/** Write to an existing object in a MetaDataTable. */
void CTF::write(MetaDataTable &MD)
{
	// From version-3.1 onwards: store kV, Cs, Q0 in optics table
	//MD.setValue(EMDL_CTF_VOLTAGE, kV);
	MD.setValue(EMDL_CTF_DEFOCUSU, DeltafU);
	MD.setValue(EMDL_CTF_DEFOCUSV, DeltafV);
	MD.setValue(EMDL_CTF_DEFOCUS_ANGLE, azimuthal_angle);
	//MD.setValue(EMDL_CTF_CS, Cs);
	MD.setValue(EMDL_CTF_BFACTOR, Bfac);
	MD.setValue(EMDL_CTF_SCALEFACTOR, scale);
	MD.setValue(EMDL_CTF_PHASESHIFT, phase_shift);
	//MD.setValue(EMDL_CTF_Q0, Q0);
}

/* Write ------------------------------------------------------------------- */
void CTF::write(std::ostream &out)
{
	MetaDataTable MD;
	MD.addObject();
	write(MD);
	MD.write(out);
}

/* Initialise the CTF ------------------------------------------------------ */
void CTF::initialise()
{
	// Change units
	RFLOAT local_Cs = Cs * 1e7;
	RFLOAT local_kV = kV * 1e3;
	rad_azimuth = DEG2RAD(azimuthal_angle);

	// Average focus and deviation
	defocus_average   = -(DeltafU + DeltafV) * 0.5;
	defocus_deviation = -(DeltafU - DeltafV) * 0.5;

	// lambda=h/sqrt(2*m*e*kV)
	//    h: Planck constant
	//    m: electron mass
	//    e: electron charge
	// lambda=0.387832/sqrt(kV*(1.+0.000978466*kV)); // Hewz: Angstroms
	// lambda=h/sqrt(2*m*e*kV)
	lambda=12.2643247 / sqrt(local_kV * (1. + local_kV * 0.978466e-6)); // See http://en.wikipedia.org/wiki/Electron_diffraction

	// Helpful constants
	// ICE: X(u)=-PI/2*deltaf(u)*lambda*u^2+PI/2*Cs*lambda^3*u^4
	//          = K1*deltaf(u)*u^2         +K2*u^4
	K1 = PI / 2 * 2 * lambda;
	K2 = PI / 2 * local_Cs * lambda * lambda * lambda;
	K3 = atan(Q0/sqrt(1-Q0*Q0));
	K4 = -Bfac / 4.;

	// Phase shift in radian
	K5 = DEG2RAD(phase_shift);

	if (Q0 < 0. || Q0 > 1.)
		REPORT_ERROR("CTF::initialise ERROR: AmplitudeContrast Q0 cannot be smaller than zero or larger than one!");

	if (ABS(DeltafU) < 1e-6 && ABS(DeltafV) < 1e-6 && ABS(Q0) < 1e-6 && ABS(Cs) < 1e-6)
		REPORT_ERROR("CTF::initialise: ERROR: CTF initialises to all-zero values. Was a correct STAR file provided?");

	// express astigmatism as a bilinear form:

	const double sin_az = sin(rad_azimuth);
	const double cos_az = cos(rad_azimuth);

	d2Matrix Q(cos_az, sin_az, -sin_az, cos_az);
	d2Matrix Qt(cos_az, -sin_az, sin_az, cos_az);
	d2Matrix D(-DeltafU, 0.0, 0.0, -DeltafV);

	d2Matrix A = Qt * D * Q;

	Axx = A(0,0);
	Axy = A(0,1);
	Ayy = A(1,1);
}

RFLOAT CTF::getLowOrderGamma(RFLOAT X, RFLOAT Y) const
{
	if (obsModel != 0 && obsModel->hasMagMatrices)
	{
		const Matrix2D<RFLOAT>& M = obsModel->getMagMatrix(opticsGroup);
		RFLOAT XX = M(0,0) * X + M(0,1) * Y;
		RFLOAT YY = M(1,0) * X + M(1,1) * Y;

		X = XX;
		Y = YY;
	}

	return getLowOrderGammaNoMag(X, Y);
}

RFLOAT CTF::getCtfFreq(RFLOAT X, RFLOAT Y)
{
	RFLOAT u2 = X * X + Y * Y;
	RFLOAT u = sqrt(u2);

	RFLOAT deltaf = getDeltaF(X, Y);

	return 2.0 * K1 * deltaf * u + 4.0 * K2 * u * u * u;
}

t2Vector<RFLOAT> CTF::getGammaGrad(RFLOAT X, RFLOAT Y) const
{
	if (obsModel != 0 && obsModel->hasMagMatrices)
	{
		const Matrix2D<RFLOAT>& M = obsModel->getMagMatrix(opticsGroup);
		RFLOAT XX = M(0,0) * X + M(0,1) * Y;
		RFLOAT YY = M(1,0) * X + M(1,1) * Y;

		X = XX;
		Y = YY;
	}

	return getGammaGradNoMag(X, Y);
}

/* Generate a complete CTF Image ------------------------------------------------------ */
void CTF::getFftwImage(MultidimArray<RFLOAT> &result, int orixdim, int oriydim, RFLOAT angpix,
                       bool do_abs, bool do_only_flip_phases, bool do_intact_until_first_peak,
                       bool do_damping, bool do_ctf_padding, bool do_intact_after_first_peak) const
{
	// Boxing the particle in a small box from the whole micrograph leads to loss of delocalised information (or aliaising in the CTF)
	// Here, calculate the CTF in a 2x larger box to support finer oscillations,
	// and then rescale the large CTF to simulate the effect of the windowing operation
	if (do_ctf_padding)
	{
		bool ctf_premultiplied=false;
		if (obsModel != 0)
		{
			ctf_premultiplied = obsModel->getCtfPremultiplied(opticsGroup);
		}

		// two-fold padding, increased to 4-fold padding for pre-multiplied CTFs
		int orixdim_pad = 2 * orixdim;
		int oriydim_pad = 2 * oriydim;
		// TODO: Such a big box may not be really necessary.....
		if (ctf_premultiplied)
		{
			orixdim_pad *= 2;
			oriydim_pad *= 2;
		}

		if (orixdim == oriydim)
		{
			thread_local CtfPadFftWorkspace ws;
			ws.ensure(orixdim_pad, orixdim);

			const int pad_hx = orixdim_pad / 2 + 1;
			if (ws.Fctf.ydim != oriydim_pad || ws.Fctf.xdim != pad_hx)
				ws.Fctf.resizeNoCp(1, 1, oriydim_pad, pad_hx);

			getFftwImage(ws.Fctf, orixdim_pad, oriydim_pad, angpix, do_abs,
			             do_only_flip_phases, do_intact_until_first_peak, do_damping, false, do_intact_after_first_peak);

			// From half to whole into aligned d_pad_real (with XmippOrigin offset = orixdim_pad / 2)
			const int pad_origin = orixdim_pad / 2;
			std::memset(ws.d_pad_real, 0, static_cast<size_t>(oriydim_pad) * static_cast<size_t>(orixdim_pad) * sizeof(RFLOAT));

			for (int i = 0; i < oriydim_pad; i++)
			{
				if (i != pad_origin)
				{
					const int ip = (i < pad_hx) ? i : (i - oriydim_pad);
					RFLOAT *row_pos = ws.d_pad_real + static_cast<size_t>(ip + pad_origin) * static_cast<size_t>(orixdim_pad);
					RFLOAT *row_neg = ws.d_pad_real + static_cast<size_t>(-ip + pad_origin) * static_cast<size_t>(orixdim_pad);
					const RFLOAT *f_row = &DIRECT_A2D_ELEM(ws.Fctf, i, 0);
					for (int j = 0; j < pad_hx - 1; j++)
					{
						const RFLOAT v = ctf_premultiplied ? (f_row[j] * f_row[j]) : f_row[j];
						row_pos[j + pad_origin] = v;
						row_neg[-j + pad_origin] = v;
					}
				}
			}

			// Forward 2D FFT (1-threaded, aligned)
#ifdef RELION_SINGLE_PRECISION
			fftwf_execute_dft_r2c(ws.plans.fwd, ws.d_pad_real, reinterpret_cast<fftwf_complex *>(ws.d_pad_ft));
#else
			fftw_execute_dft_r2c(ws.plans.fwd, ws.d_pad_real, reinterpret_cast<fftw_complex *>(ws.d_pad_ft));
#endif

			// Downsize windowFourierTransform + 1/(orixdim_pad * oriydim_pad) normalization
			const int out_hx = orixdim / 2 + 1;
			const RFLOAT inv_pad_n = (RFLOAT)1.0 / static_cast<RFLOAT>(static_cast<size_t>(orixdim_pad) * static_cast<size_t>(oriydim_pad));
			for (int i = 0; i < orixdim; i++)
			{
				const int ip = (i < out_hx) ? i : (i - orixdim);
				const int ii = (ip < 0) ? (ip + oriydim_pad) : ip;
				const Complex *src_row = ws.d_pad_ft + static_cast<size_t>(ii) * static_cast<size_t>(pad_hx);
				Complex *dst_row = ws.d_out_ft + static_cast<size_t>(i) * static_cast<size_t>(out_hx);
				for (int j = 0; j < out_hx; j++)
				{
					dst_row[j].real = src_row[j].real * inv_pad_n;
					dst_row[j].imag = src_row[j].imag * inv_pad_n;
				}
			}

			// Inverse 2D FFT (1-threaded, aligned)
#ifdef RELION_SINGLE_PRECISION
			fftwf_execute_dft_c2r(ws.plans.bwd, reinterpret_cast<fftwf_complex *>(ws.d_out_ft), ws.d_out_real);
#else
			fftw_execute_dft_c2r(ws.plans.bwd, reinterpret_cast<fftw_complex *>(ws.d_out_ft), ws.d_out_real);
#endif

			// From whole to half (with XmippOrigin offset = orixdim / 2)
			const int out_origin = orixdim / 2;
			const int rydim = YSIZE(result);
			const int rxdim = XSIZE(result);
			for (int i = 0; i < rydim; i++)
			{
				if (i != rydim / 2)
				{
					const int ip = (i < rxdim) ? i : (i - rydim);
					const RFLOAT *src_row = ws.d_out_real + static_cast<size_t>(ip + out_origin) * static_cast<size_t>(orixdim);
					RFLOAT *dst_row = &DIRECT_A2D_ELEM(result, i, 0);
					for (int j = 0; j < rxdim - 1; j++)
					{
						const RFLOAT val = src_row[j + out_origin];
						if (ctf_premultiplied)
						{
							if (val < 0.)
								dst_row[j] = 0.;
							else if (val > 1.)
								dst_row[j] = 1.;
							else
								dst_row[j] = sqrt(val);
						}
						else
							dst_row[j] = val;
					}
				}
			}
		}
		else
		{
			MultidimArray<RFLOAT> Fctf(oriydim_pad, orixdim_pad/2 + 1);

			getFftwImage(Fctf, orixdim_pad, oriydim_pad, angpix, do_abs,
			             do_only_flip_phases, do_intact_until_first_peak, do_damping, false, do_intact_after_first_peak);

			// From half to whole
			MultidimArray<RFLOAT> Mctf(oriydim_pad, orixdim_pad);
			Mctf.setXmippOrigin();
			for (int i = 0 ; i<YSIZE(Fctf); i++)
			{
				if (i != YSIZE(Fctf)/2)
				{
					int ip = (i < XSIZE(Fctf)) ? i : i - YSIZE(Fctf);
					for (int j = 0; j<XSIZE(Fctf)-1; j++)
					{
						if (ctf_premultiplied)
						{
							A2D_ELEM(Mctf, ip, j) = DIRECT_A2D_ELEM(Fctf, i, j) * DIRECT_A2D_ELEM(Fctf, i, j);
							A2D_ELEM(Mctf, -ip, -j) = DIRECT_A2D_ELEM(Fctf, i, j) * DIRECT_A2D_ELEM(Fctf, i, j);
						}
						else
						{
							A2D_ELEM(Mctf, ip, j) = DIRECT_A2D_ELEM(Fctf, i, j);
							A2D_ELEM(Mctf, -ip, -j) = DIRECT_A2D_ELEM(Fctf, i, j);
						}
					}
				}
			}

			resizeMap(Mctf, orixdim);
			Mctf.setXmippOrigin();

			// From whole to half
			for (int i = 0 ; i<YSIZE(result); i++)
			{
				if (i != YSIZE(result)/2)
				{
					int ip = (i < XSIZE(result)) ? i : i - YSIZE(result);
					for (int j = 0; j<XSIZE(result)-1; j++)
					{
						if (ctf_premultiplied)
						{
							if (A2D_ELEM(Mctf, ip, j) < 0.)
								DIRECT_A2D_ELEM(result, i, j) = 0.;
							else if (A2D_ELEM(Mctf, ip, j) > 1.)
								DIRECT_A2D_ELEM(result, i, j) = 1.;
							else
								DIRECT_A2D_ELEM(result, i, j) = sqrt(A2D_ELEM(Mctf, ip, j));
						}
						else
							DIRECT_A2D_ELEM(result, i, j) = A2D_ELEM(Mctf, ip, j);
					}
				}
			}
		}
	}
	else
	{
		const RFLOAT inv_xs = (RFLOAT)1.0 / ((RFLOAT)orixdim * angpix);
		const RFLOAT inv_ys = (RFLOAT)1.0 / ((RFLOAT)oriydim * angpix);
		const bool hasMag = (obsModel != 0 && obsModel->hasMagMatrices);
		RFLOAT M00 = 1.0, M01 = 0.0, M10 = 0.0, M11 = 1.0;
		if (hasMag)
		{
			const Matrix2D<RFLOAT>& M = obsModel->getMagMatrix(opticsGroup);
			M00 = M(0, 0); M01 = M(0, 1);
			M10 = M(1, 0); M11 = M(1, 1);
		}
		const bool apply_dose_damp = do_damping && (dose >= 0.0);
		const bool apply_bfac_damp = do_damping && (dose < 0.0) && (K4 != 0.0);
		const bool fast_path = !hasMag && !apply_dose_damp && !apply_bfac_damp &&
		                       !do_abs && !do_only_flip_phases &&
		                       !do_intact_until_first_peak && !do_intact_after_first_peak;
		const RFLOAT K1_Axx = K1 * Axx;
		const RFLOAT K1_2Axy = K1 * (RFLOAT)2.0 * Axy;
		const RFLOAT K1_Ayy = K1 * Ayy;
		const RFLOAT gamma_const = -K5 - K3;

		if (obsModel != 0 && obsModel->hasEvenZernike)
		{
			if (orixdim != oriydim)
			{
				REPORT_ERROR_STR("CTF::getFftwImage: symmetric aberrations are currently only "
				                 << "supported for square images.\n");
			}

			if (obsModel->getBoxSize(opticsGroup) != orixdim)
			{
				REPORT_ERROR_STR("CTF::getFftwImage: requested output image size "
				                 << orixdim << " is not consistent with that in the optics group table "
				                 << obsModel->getBoxSize(opticsGroup) << "\n");
			}

			if (fabs(obsModel->getPixelSize(opticsGroup) - angpix) > 1e-4)
			{
				REPORT_ERROR_STR("CTF::getFftwImage: requested pixel size "
				                 << angpix << " is not consistent with that in the optics group table "
				                 << obsModel->getPixelSize(opticsGroup) << "\n");
			}

			const BufferedImage<RFLOAT>& gammaOffset = obsModel->getGammaOffset(opticsGroup, oriydim);
			const int rydim = result.ydim;
			const int rxdim = result.xdim;
			const int half_y = rydim / 2;

			if (fast_path)
			{
				for (int y1 = 0; y1 < rydim; y1++)
				{
					const RFLOAT y = (y1 <= half_y) ? (y1 * inv_ys) : ((y1 - rydim) * inv_ys);
					const RFLOAT y2 = y * y;
					const RFLOAT y_quad = K1_Ayy * y2 + gamma_const;
					const RFLOAT y_lin = K1_2Axy * y;
					const int y0 = (y1 <= half_y) ? y1 : (gammaOffset.ydim + y1 - rydim);
					RFLOAT* out_row = &DIRECT_A2D_ELEM(result, y1, 0);
					for (int x1 = 0; x1 < rxdim; x1++)
					{
						const RFLOAT x = x1 * inv_xs;
						const RFLOAT u2 = x * x + y2;
						const RFLOAT gamma = K1_Axx * x * x + y_lin * x + y_quad + K2 * (u2 * u2) + gammaOffset(x1, y0);
						RFLOAT retval = -sin(gamma) * scale;
						if (fabs(retval) < 1e-8)
							retval = SGN(retval) * 1e-8;
						out_row[x1] = retval;
					}
				}
			}
			else
			{
				const int prep_m = ctfPrepMode();
				std::shared_ptr<const std::vector<RFLOAT> > dose_lut;
				const RFLOAT *dose_lut_p = nullptr;
				if (apply_dose_damp && !hasMag && prep_m > 0)
				{
					dose_lut = CtfDoseDampLutCache::instance().getOrBuild(
						rydim, rxdim, orixdim, oriydim, half_y + 1, angpix);
					dose_lut_p = dose_lut->data();
				}

				for (int y1 = 0; y1 < rydim; y1++)
				{
					const RFLOAT y_raw = (y1 <= half_y) ? (y1 * inv_ys) : ((y1 - rydim) * inv_ys);
					const int y0 = (y1 <= half_y) ? y1 : (gammaOffset.ydim + y1 - rydim);
					RFLOAT* out_row = &DIRECT_A2D_ELEM(result, y1, 0);
					const RFLOAT *lut_row = (dose_lut_p != nullptr) ? (dose_lut_p + (size_t)y1 * (size_t)rxdim) : nullptr;
					for (int x1 = 0; x1 < rxdim; x1++)
					{
						RFLOAT x = x1 * inv_xs;
						RFLOAT y = y_raw;
						if (hasMag)
						{
							const RFLOAT xd = M00 * x + M01 * y;
							const RFLOAT yd = M10 * x + M11 * y;
							x = xd; y = yd;
						}
						const RFLOAT u2 = x * x + y * y;
						const RFLOAT gamma = K1_Axx * x * x + K1_2Axy * x * y + K1_Ayy * y * y + K2 * (u2 * u2) + gamma_const + gammaOffset(x1, y0);
						RFLOAT retval;
						if ((do_intact_until_first_peak && ABS(gamma) < PI/2.) ||
						    (do_intact_after_first_peak && ABS(gamma) > PI/2.))
							retval = 1.;
						else
							retval = -sin(gamma);
						if (apply_dose_damp)
						{
							if (lut_row != nullptr)
							{
								const RFLOAT damp_lut = exp(dose * lut_row[x1]);
								if (prep_m == 2)
								{
									const RFLOAT d0_ref = 0.245 * pow(u2, -0.8325) + 2.81;
									const RFLOAT damp_ref = exp(-0.5 * dose / d0_ref);
									const double diff = std::fabs((double)damp_lut - (double)damp_ref);
#ifdef RELION_SINGLE_PRECISION
									const double tol = 1e-5;
#else
									const double tol = 1e-12;
#endif
									if (!std::isfinite((double)damp_lut) || diff > tol)
										REPORT_ERROR("RELION_CPU_SKIP_ALIGN_PREP=2 self-check FAILED: CTF dose-damp LUT mismatch");
								}
								retval *= damp_lut;
							}
							else
							{
								RFLOAT d0 = 0.245 * pow(u2, -0.8325) + 2.81;
								retval *= exp(-0.5 * dose / d0);
							}
						}
						else if (apply_bfac_damp)
						{
							retval *= exp(K4 * u2);
						}
						if (do_abs)
							retval = ABS(retval);
						else if (do_only_flip_phases)
							retval = (retval < 0.) ? -1. : 1.;
						retval *= scale;
						if (fabs(retval) < 1e-8)
							retval = SGN(retval) * 1e-8;
						out_row[x1] = retval;
					}
				}
			}
		}
		else
		{
			const long int rydim = YSIZE(result);
			const long int rxdim = XSIZE(result);
			if (fast_path)
			{
				for (long int i = 0; i < rydim; i++)
				{
					const long int ip = (i < rxdim) ? i : (i - rydim);
					const RFLOAT y = (RFLOAT)ip * inv_ys;
					const RFLOAT y2 = y * y;
					const RFLOAT y_quad = K1_Ayy * y2 + gamma_const;
					const RFLOAT y_lin = K1_2Axy * y;
					RFLOAT* out_row = &DIRECT_A2D_ELEM(result, i, 0);
					for (long int j = 0; j < rxdim; j++)
					{
						const RFLOAT x = (RFLOAT)j * inv_xs;
						const RFLOAT u2 = x * x + y2;
						const RFLOAT gamma = K1_Axx * x * x + y_lin * x + y_quad + K2 * (u2 * u2);
						RFLOAT retval = -sin(gamma) * scale;
						if (fabs(retval) < 1e-8)
							retval = SGN(retval) * 1e-8;
						out_row[j] = retval;
					}
				}
			}
			else
			{
				const int prep_m = ctfPrepMode();
				std::shared_ptr<const std::vector<RFLOAT> > dose_lut;
				const RFLOAT *dose_lut_p = nullptr;
				if (apply_dose_damp && !hasMag && prep_m > 0)
				{
					dose_lut = CtfDoseDampLutCache::instance().getOrBuild(
						(int)rydim, (int)rxdim, orixdim, oriydim, (int)rxdim, angpix);
					dose_lut_p = dose_lut->data();
				}

				for (long int i = 0; i < rydim; i++)
				{
					const long int ip = (i < rxdim) ? i : (i - rydim);
					const RFLOAT y_raw = (RFLOAT)ip * inv_ys;
					RFLOAT* out_row = &DIRECT_A2D_ELEM(result, i, 0);
					const RFLOAT *lut_row = (dose_lut_p != nullptr) ? (dose_lut_p + (size_t)i * (size_t)rxdim) : nullptr;
					for (long int j = 0; j < rxdim; j++)
					{
						RFLOAT x = (RFLOAT)j * inv_xs;
						RFLOAT y = y_raw;
						if (hasMag)
						{
							const RFLOAT xd = M00 * x + M01 * y;
							const RFLOAT yd = M10 * x + M11 * y;
							x = xd; y = yd;
						}
						const RFLOAT u2 = x * x + y * y;
						const RFLOAT gamma = K1_Axx * x * x + K1_2Axy * x * y + K1_Ayy * y * y + K2 * (u2 * u2) + gamma_const;
						RFLOAT retval;
						if ((do_intact_until_first_peak && ABS(gamma) < PI/2.) ||
						    (do_intact_after_first_peak && ABS(gamma) > PI/2.))
							retval = 1.;
						else
							retval = -sin(gamma);
						if (apply_dose_damp)
						{
							if (lut_row != nullptr)
							{
								const RFLOAT damp_lut = exp(dose * lut_row[j]);
								if (prep_m == 2)
								{
									const RFLOAT d0_ref = 0.245 * pow(u2, -0.8325) + 2.81;
									const RFLOAT damp_ref = exp(-0.5 * dose / d0_ref);
									const double diff = std::fabs((double)damp_lut - (double)damp_ref);
#ifdef RELION_SINGLE_PRECISION
									const double tol = 1e-5;
#else
									const double tol = 1e-12;
#endif
									if (!std::isfinite((double)damp_lut) || diff > tol)
										REPORT_ERROR("RELION_CPU_SKIP_ALIGN_PREP=2 self-check FAILED: CTF dose-damp LUT mismatch");
								}
								retval *= damp_lut;
							}
							else
							{
								RFLOAT d0 = 0.245 * pow(u2, -0.8325) + 2.81;
								retval *= exp(-0.5 * dose / d0);
							}
						}
						else if (apply_bfac_damp)
						{
							retval *= exp(K4 * u2);
						}
						if (do_abs)
							retval = ABS(retval);
						else if (do_only_flip_phases)
							retval = (retval < 0.) ? -1. : 1.;
						retval *= scale;
						if (fabs(retval) < 1e-8)
							retval = SGN(retval) * 1e-8;
						out_row[j] = retval;
					}
				}
			}
		}
	}
}

/* Generate a complete CTFP (complex) image (with sector along angle) ------------------------------------------------------ */
void CTF::getCTFPImage(MultidimArray<Complex> &result, int orixdim, int oriydim, RFLOAT angpix,
                       bool is_positive, float angle)
{
	if (angle < 0 || angle >= 360.)
	{
		REPORT_ERROR("CTF::getCTFPImage: angle should be in [0,360>");
	}

	// Angles larger than 180 are the inverse of the other half!
	if (angle >= 180.)
	{
		angle -= 180.;
		is_positive = !is_positive;
	}

	float anglerad = DEG2RAD(angle);

	RFLOAT xs = (RFLOAT)orixdim * angpix;
	RFLOAT ys = (RFLOAT)oriydim * angpix;

	bool hasMag;
	RFLOAT m00, m01, m10, m11;
	getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

	if (obsModel != 0 && obsModel->hasEvenZernike)
	{
		if (orixdim != oriydim)
		{
			REPORT_ERROR_STR("CTF::getFftwImage: symmetric aberrations are currently only "
					 << "supported for square images.\n");
		}

		const BufferedImage<RFLOAT>& gammaOffset = obsModel->getGammaOffset(opticsGroup, oriydim);

		if (   gammaOffset.xdim < result.xdim
			|| gammaOffset.ydim < result.ydim)
		{
			REPORT_ERROR_STR("CTF::getFftwImage: requested output image is larger than the original: "
					 << gammaOffset.xdim << "x" << gammaOffset.ydim << " available, "
					 << result.xdim << "x" << result.ydim << " requested\n");
		}

		for (int y1 = 0; y1 < result.ydim; y1++)
		for (int x1 = 0; x1 < result.xdim; x1++)
		{
			RFLOAT x = x1 / xs;
			RFLOAT y = y1 <= result.ydim/2? y1 / ys : (y1 - result.ydim) / ys;
			RFLOAT myangle = (x * x + y * y > 0) ? acos(y / sqrt(x * x + y * y)) : 0; // dot-product with Y-axis: (0,1)
			const int x0 = x1;
			const int y0 = y1 <= result.ydim/2? y1 : gammaOffset.ydim + y1 - result.ydim;

			RFLOAT xm = x, ym = y;
			if (hasMag)
			{
				xm = m00 * x + m01 * y;
				ym = m10 * x + m11 * y;
			}
			if (myangle >= anglerad)
				DIRECT_A2D_ELEM(result, y1, x1) = getCTFPNoMag(xm, ym, is_positive, gammaOffset(x0, y0));
			else
				DIRECT_A2D_ELEM(result, y1, x1) = getCTFPNoMag(xm, ym, !is_positive, gammaOffset(x0, y0));
		}
	}
	else
	{
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(result)
		{
			RFLOAT x = (RFLOAT)jp / xs;
			RFLOAT y = (RFLOAT)ip / ys;
			RFLOAT myangle = (x * x + y * y > 0) ? acos(y / sqrt(x * x + y * y)) : 0; // dot-product with Y-axis: (0,1)

			RFLOAT xm = x, ym = y;
			if (hasMag)
			{
				xm = m00 * x + m01 * y;
				ym = m10 * x + m11 * y;
			}
			if (myangle >= anglerad)
			{
				DIRECT_A2D_ELEM(result, i, j) = getCTFPNoMag(xm, ym, is_positive);
			}
			else
			{
				DIRECT_A2D_ELEM(result, i, j) = getCTFPNoMag(xm, ym, !is_positive);
			}
		}
	}
	// Special line along the vertical Y-axis, where FFTW stores both Friedel mates and Friedel symmetry needs to remain
	if (angle == 0.)
	{
		int dim = YSIZE(result);
		int hdim = dim/2;

		for (int i = hdim + 1; i < dim; i++)
		{
			DIRECT_A2D_ELEM(result, i, 0) = conj(DIRECT_A2D_ELEM(result, dim - i, 0));
		}
	}
}

void CTF::getCenteredImage(MultidimArray<RFLOAT> &result, RFLOAT Tm,
                           bool do_abs, bool do_only_flip_phases, bool do_intact_until_first_peak, bool do_damping, bool do_intact_after_first_peak)
{
	result.setXmippOrigin();
	RFLOAT xs = (RFLOAT)XSIZE(result) * Tm;
	RFLOAT ys = (RFLOAT)YSIZE(result) * Tm;

	bool hasMag;
	RFLOAT m00, m01, m10, m11;
	getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

	FOR_ALL_ELEMENTS_IN_ARRAY2D(result)
	{
		RFLOAT x = (RFLOAT)j / xs;
		RFLOAT y = (RFLOAT)i / ys;
		if (hasMag)
		{
			const RFLOAT xd = m00 * x + m01 * y;
			const RFLOAT yd = m10 * x + m11 * y;
			x = xd; y = yd;
		}
		A2D_ELEM(result, i, j) = getCTFNoMag(x, y, do_abs, do_only_flip_phases, do_intact_until_first_peak, do_damping, 0.0, do_intact_after_first_peak);
	}
}

void CTF::get1DProfile(MultidimArray < RFLOAT > &result, RFLOAT angle, RFLOAT Tm,
                       bool do_abs, bool do_only_flip_phases, bool do_intact_until_first_peak, bool do_damping, bool do_intact_after_first_peak)
{

	result.setXmippOrigin();
	RFLOAT xs = (RFLOAT)XSIZE(result) * Tm; // assuming result is at the image size!

	bool hasMag;
	RFLOAT m00, m01, m10, m11;
	getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

	FOR_ALL_ELEMENTS_IN_ARRAY1D(result)
	{
		RFLOAT x = (COSD(angle) * (RFLOAT)i) / xs;
		RFLOAT y = (SIND(angle) * (RFLOAT)i) / xs;
		if (hasMag)
		{
			const RFLOAT xd = m00 * x + m01 * y;
			const RFLOAT yd = m10 * x + m11 * y;
			x = xd; y = yd;
		}
		A1D_ELEM(result, i) = getCTFNoMag(x, y, do_abs, do_only_flip_phases, do_intact_until_first_peak, do_damping, 0.0, do_intact_after_first_peak);
	}
}

void CTF::applyWeightEwaldSphereCurvature(MultidimArray<RFLOAT>& result, int orixdim, int oriydim,
                                          RFLOAT angpix, RFLOAT particle_diameter)
{
	RFLOAT xs = (RFLOAT)orixdim * angpix;
	RFLOAT ys = (RFLOAT)oriydim * angpix;

	bool hasMag;
	RFLOAT m00, m01, m10, m11;
	getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(result)
	{
		RFLOAT xu = (RFLOAT)jp / xs;
		RFLOAT yu = (RFLOAT)ip / ys;

		RFLOAT x = m00 * xu + m01 * yu;
		RFLOAT y = m10 * xu + m11 * yu;

		const RFLOAT astigDefocus = Axx * x * x + 2.0 * Axy * x * y + Ayy * y * y;
		RFLOAT u2 = x * x + y * y;
		RFLOAT u4 = u2 * u2;
		RFLOAT gamma = K1 * astigDefocus + K2 * u4 - K5 - K3;

		RFLOAT deltaf = u2 > 0.0? std::abs(astigDefocus / u2) : 0.0;
		RFLOAT inv_d = sqrt(u2);
		RFLOAT aux = 2.0 * deltaf * lambda * inv_d / particle_diameter;
		RFLOAT A = (aux > 1.0)? 0.0 : (2.0/PI) * (acos(aux) - aux * sin(acos(aux)));

		DIRECT_A2D_ELEM(result, i, j) = 1.0 + A * (2.0 * fabs(-sin(gamma)) - 1.0);
		// Keep everything on the same scale inside RELION, where we use sin(chi), not 2sin(chi)
		DIRECT_A2D_ELEM(result, i, j) *= 0.5;
	}
}

void CTF::applyWeightEwaldSphereCurvature_new(MultidimArray<RFLOAT>& result, int orixdim, int oriydim,
                                              RFLOAT angpix, RFLOAT particle_diameter)
{
	const int s = oriydim;
	const int sh = s/2 + 1;
	const double as = angpix * s;
	const double Dpx = particle_diameter / angpix;

	bool hasMag;
	RFLOAT m00, m01, m10, m11;
	getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

	for (int yi = 0; yi < s;  yi++)
	for (int xi = 0; xi < sh; xi++)
	{
		double x = xi / as;
		double y = yi < sh? yi / as : (yi - s) / as;
		if (hasMag)
		{
			const double xd = m00 * x + m01 * y;
			const double yd = m10 * x + m11 * y;
			x = xd; y = yd;
		}

		// shift of this frequency resulting from CTF:
		const t2Vector<RFLOAT> shift2D = RFLOAT(1.0 / (2 * angpix * PI)) * getGammaGradNoMag(x, y);
		const double shift1D = 2.0 * shift2D.length();

		// angle between the intersection points of the two circles and the center
		const double alpha = shift1D > Dpx? 0.0 : 2.0 * acos(shift1D / Dpx);

		// area of intersection between the two circles, divided by the area of the circle
		RFLOAT A = (alpha == 0.0)? 0.0 : (1.0/PI) * (alpha - sin(alpha));

		// abs. value of CTFR (no damping):
		const double ctf_val = getCTFNoMag(x, y, true, false, false, false, 0.0);

		DIRECT_A2D_ELEM(result, yi, xi) = 1.0 + A * (2.0 * ctf_val - 1.0);

		// Keep everything on the same scale inside RELION, where we use sin(chi), not 2sin(chi)
		DIRECT_A2D_ELEM(result, yi, xi) *= 0.5;
	}
}

void CTF::applyWeightEwaldSphereCurvature_noAniso(MultidimArray <RFLOAT> &result, int orixdim, int oriydim,
                                                  RFLOAT angpix, RFLOAT particle_diameter)
{
	RFLOAT xs = (RFLOAT)orixdim * angpix;
	RFLOAT ys = (RFLOAT)oriydim * angpix;
	FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(result)
	{
		RFLOAT x = (RFLOAT)jp / xs;
		RFLOAT y = (RFLOAT)ip / ys;
		RFLOAT deltaf = fabs(getDeltaF(x, y));
		RFLOAT inv_d = sqrt(x * x + y * y);
		RFLOAT aux = (2. * deltaf * lambda * inv_d) / (particle_diameter);
		RFLOAT A = (aux > 1.) ? 0. : (2. / PI) * (acos(aux) - aux * sin(acos(aux)));
		DIRECT_A2D_ELEM(result, i, j) = 1. + A * (2.*fabs(getCTF(x, y)) - 1.);
		// Keep everything on the same scale inside RELION, where we use sin(chi), not 2sin(chi)
		DIRECT_A2D_ELEM(result, i, j) *= 0.5;
	}
}

void CTF::applyEwaldMask(RawImage<RFLOAT>& weight, int orixdim, int oriydim, RFLOAT angpix, RFLOAT particle_diameter)
{
	const double xs = orixdim * angpix;
	const double ys = oriydim * angpix;
	
	const int w = orixdim;
	const int h = oriydim;
	const int wh = w / 2  + 1;
	const int my = oriydim / 2;
	
	for (int yi = 0; yi < h;  yi++)
	for (int xi = 0; xi < wh; xi++)
	{
		const double x = xi / xs;
		const double y = (yi < my? yi : yi - h) / ys;
		                  
		const double deltaf = std::abs(getDeltaF(x, y));
		const double inv_d = sqrt(x * x + y * y);
		const double aux = (2. * deltaf * lambda * inv_d) / (particle_diameter);
		const double A = (aux > 1.) ? 0. : (2. / PI) * (acos(aux) - aux * sin(acos(aux)));
		
		weight(xi,yi) = 0.5 * (1 + A * (2 * std::abs(weight(xi,yi)) - 1));
	}	
}

std::vector<double> CTF::getK() const
{
	// offset by one to maintain indices (K[1] = K1)
	return std::vector<double>{0, K1, K2, K3, K4, K5};
}

double CTF::getAxx() const
{
	return Axx;
}

double CTF::getAxy() const
{
	return Axy;
}

double CTF::getAyy() const
{
	return Ayy;
}

void CTF::setDefocusMatrix(double axx, double axy, double ayy)
{
	Axx = axx;
	Axy = axy;
	Ayy = ayy;
}

size_t CTF::getDoseDampLutCacheSize()
{
	return CtfDoseDampLutCache::instance().size();
}
