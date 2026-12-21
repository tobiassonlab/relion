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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include "src/exp_model.h"
#include "src/local_cache.h"
#include "src/mrcs_reader.h"
#include <sys/statvfs.h>
#include <unistd.h>
using namespace gravis;

struct Experiment::LazyScratchState
{
	bool active = false;
	std::vector<long int> nr_slots;
	std::vector<std::unique_ptr<std::atomic<uint8_t>[]>> lazy_slot_state;
	std::vector<int> out_fds;
	std::vector<FileName> out_mrcs_names;
	std::vector<size_t> og_slice_bytes;
	std::vector<int> og_nx;
	std::vector<int> og_ny;
	std::mutex fallback_io_mtx;
	MrcsFastReader::MrcsFdCache src_fd_cache;

	LazyScratchState() = default;
	~LazyScratchState()
	{
		for (size_t i = 0; i < out_fds.size(); i++)
		{
			if (out_fds[i] >= 0)
			{
				::close(out_fds[i]);
				out_fds[i] = -1;
			}
		}
		src_fd_cache.clear();
	}
	LazyScratchState(const LazyScratchState &) = delete;
	LazyScratchState &operator=(const LazyScratchState &) = delete;
};

void Experiment::resetLazyScratch()
{
	lazy_scratch.reset();
}

bool Experiment::isLazyScratchEnabled() const
{
	return (lazy_scratch && lazy_scratch->active);
}

long int Experiment::numberOfParticles(int random_subset)
{
	if (random_subset == 0)
		return particles.size();
	else if (random_subset == 1)
		return nr_particles_subset1;
	else if (random_subset == 2)
		return nr_particles_subset2;
	else
		REPORT_ERROR("ERROR: Experiment::numberOfParticles invalid random_subset: " + integerToString(random_subset));
}

// Get the total number of images in a given particle
long int Experiment::numberOfImagesInParticle(long int part_id)
{
	return particles[part_id].images.size();
}

long int Experiment::numberOfGroups()
{
	return groups.size();
}

int Experiment::numberOfOpticsGroups()
{
	return obsModel.numberOfOpticsGroups();
}

bool Experiment::hasCtfPremultiplied()
{
	for (int og = 0; og < numberOfOpticsGroups(); og++)
		if (obsModel.getCtfPremultiplied(og)) return true;

	return false;
}

bool Experiment::hasCtfCorrected()
{
    for (int og = 0; og < numberOfOpticsGroups(); og++)
        if (obsModel.getCtfCorrected(og)) return true;

    return false;
}

RFLOAT Experiment::getOpticsPixelSize(int optics_group)
{
	return obsModel.getPixelSize(optics_group);
}

int Experiment::getOpticsImageSize(int optics_group)
{
	return obsModel.getBoxSize(optics_group);
}

long int Experiment::getGroupId(long int part_id)
{
	return particles[part_id].group_id;
}

int Experiment::getOpticsGroup(long part_id)
{
	return particles[part_id].optics_group;
}

int Experiment::getRandomSubset(long int part_id)
{
	return particles[part_id].random_subset;
}

RFLOAT Experiment::getImagePixelSize(long int part_id)
{
	int optics_group = particles[part_id].optics_group;
	return obsModel.getPixelSize(optics_group);
}

Matrix2D<RFLOAT> Experiment::getRotationMatrix(long int part_id, int img_id)
{
    return particles[part_id].images[img_id].Aproj;
}

void Experiment::getTranslationInTiltSeries(long int part_id, int img_id,
                                                        RFLOAT shift3d_x, RFLOAT shift3d_y, RFLOAT shift3d_z,
                                                        RFLOAT &shift2d_x, RFLOAT &shift2d_y, RFLOAT &shift2d_z)
{
    Matrix2D<RFLOAT> Aproj = particles[part_id].images[img_id].Aproj;
    shift2d_x = Aproj(0,0) * shift3d_x + Aproj(0,1) * shift3d_y + Aproj(0,2) * shift3d_z;
    shift2d_y = Aproj(1,0) * shift3d_x + Aproj(1,1) * shift3d_y + Aproj(1,2) * shift3d_z;
    shift2d_z = 0.;
}

void Experiment::getNumberOfParticlesPerGroup(std::vector<long int> &nr_particles_per_group, int random_subset)
{
	nr_particles_per_group.resize(groups.size());
	for (long int i = 0; i < nr_particles_per_group.size(); i++)
		nr_particles_per_group[i] = 0.;

	for (long int part_id = 0; part_id < particles.size(); part_id++)
	{
		if (random_subset == 0 || particles[part_id].random_subset == random_subset)
		{
			nr_particles_per_group[particles[part_id].group_id] += 1;
		}
	}

}

void Experiment::getNumberOfParticlesPerOpticsGroup(std::vector<long int> &nr_particles_per_optics_group, int random_subset)
{
	nr_particles_per_optics_group.resize(obsModel.numberOfOpticsGroups());
	for (long int i = 0; i < nr_particles_per_optics_group.size(); i++)
		nr_particles_per_optics_group[i] = 0.;

	for (long int part_id = 0; part_id < particles.size(); part_id++)
	{
		if (random_subset == 0 || particles[part_id].random_subset == random_subset)
		{
			nr_particles_per_optics_group[particles[part_id].optics_group] += 1;
		}
	}
}

MetaDataTable Experiment::getMetaDataParticle(long int part_id)
{
	MetaDataTable result;
	result.addObject(MDimg.getObject(part_id));
	return result;
}

FileName Experiment::getMicrographName(long int part_id)
{
	FileName micname="";
	if (is_3D || is_tomo)
	{
		MDimg.getValue(EMDL_TOMO_NAME, micname, part_id);
	}
	else
	{
		MDimg.getValue(EMDL_MICROGRAPH_NAME, micname, part_id);
	}

	return micname;
}

void Experiment::addParticle(std::string img_name, int optics_group, long int group_id, int random_subset, int tomogram_id)
{

    if (optics_group >= obsModel.numberOfOpticsGroups())
        REPORT_ERROR("Experiment::addImageToParticle: optics_group out of range");

    if (group_id >= groups.size())
        REPORT_ERROR("Experiment::addImageToParticle: group_id out of range");

    ExpParticle particle;
	particle.id = particles.size();
    particle.name = img_name;
    particle.tomogram_id = tomogram_id;
	particle.random_subset = random_subset;
    particle.optics_group = optics_group;
    particle.group_id = group_id;

    nr_particles_per_optics_group[optics_group]++;
    particle.optics_group_id = nr_particles_per_optics_group[optics_group] - 1;

	// Push back this particle in the particles vector and its sorted index in sorted_idx
	sorted_idx.push_back(particles.size());
	particles.push_back(particle);

    return;
}

void Experiment::addImageToParticle(long int part_id, d4Matrix *Aproj, CTF *ctf, float dose, double BfactorPerElectronDose)
{

    Matrix2D<RFLOAT> A(3,3);
    if (Aproj == NULL)
    {
        A.initIdentity();
    }
    else
    {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                A(i, j) = (*Aproj)(i, j);
    }

	ExpImage img;
    if (ctf == NULL)
    {
        img.defU = img.defV = img.defAngle = img.phase_shift = 0.;
        img.scale = 1.;
    }
    else
    {
        img.defU = ctf->DeltafU;
        img.defV = ctf->DeltafV;
        img.defAngle = ctf->azimuthal_angle;
        img.scale = ctf->scale;
        img.phase_shift = ctf->phase_shift;
    }

	img.particle_id = part_id;
	img.Aproj = A;

    if (BfactorPerElectronDose > 0.)
    {
        img.dose = -999.;
        img.bfactor = BfactorPerElectronDose * dose;
    }
    else
    {
        img.dose = dose;
        img.bfactor = 0.;
    }

	// Push back this particle in the particles vector
	particles[part_id].images.push_back(img);

	return;
}

long int Experiment::addGroup(std::string group_name, int _optics_group)
{
	// Add new group to this Experiment
	ExpGroup group;
	group.id = groups.size(); // start counting groups at 0!
	group.optics_group = _optics_group;
	group.name = group_name;

	// Push back this group
	groups.push_back(group);

	// Return the id in the groups vector
	return group.id;
}

void Experiment::divideParticlesInRandomHalves(int seed, bool do_helical_refine)
{
	// Only do this if the random_subset of all original_particles is zero
	bool all_are_zero = true;
	bool some_are_zero = false;
	nr_particles_subset1 = 0;
	nr_particles_subset2 = 0;
	for (long int i = 0; i < particles.size(); i++)
	{
		int random_subset = particles[i].random_subset;
		if (random_subset != 0)
		{
			all_are_zero = false;
			// Keep track of how many particles there are in each subset
			if (random_subset == 1)
				nr_particles_subset1++;
			else if (random_subset == 2)
				nr_particles_subset2++;
			else
				REPORT_ERROR("ERROR Experiment::divideParticlesInRandomHalves: invalid number for random subset (i.e. not 1 or 2): " + integerToString(random_subset));
		}
		else
			some_are_zero = true;

		if (!all_are_zero && some_are_zero)
			REPORT_ERROR("ERROR Experiment::divideParticlesInRandomHalves: some random subset values are zero and others are not. They should all be zero, or all bigger than zero!");
	}

	if (all_are_zero)
	{
		// Only randomise them if the random_subset values were not read in from the STAR file
		RandomStream rng(seed, RANDOM_HALVES, 0);
		if (do_helical_refine)
		{
			std::string mic_name, img_name;
			int nr_swaps, nr_segments_subset1, nr_segments_subset2, helical_tube_id;
			std::map<std::string, int> map_mics;
			std::map<std::string, int>::const_iterator ii_map;
			std::vector<std::pair<std::string, int> > vec_mics;

			bool divide_according_to_helical_tube_id = false;
			if (MDimg.containsLabel(EMDL_PARTICLE_HELICAL_TUBE_ID))
				divide_according_to_helical_tube_id = true;

			// Count micrograph names
			map_mics.clear();
			for (long int part_id = 0; part_id < particles.size(); part_id++)
			{
				// Get name of micrograph of the first image in this particle
				mic_name = getMicrographName(part_id);
				if (divide_according_to_helical_tube_id)
				{
					MDimg.getValue(EMDL_PARTICLE_HELICAL_TUBE_ID, helical_tube_id, part_id);
					if (helical_tube_id < 1)
						REPORT_ERROR("ERROR Experiment::divideParticlesInRandomHalves: Helical tube ID should be positive integer!");
					mic_name += std::string("_TUBEID_");
					mic_name += std::string(integerToString(helical_tube_id));
				}
				if ((map_mics.insert(std::make_pair(mic_name, 1))).second == false)
					map_mics[mic_name]++;
			}

			vec_mics.clear();
			for (ii_map = map_mics.begin(); ii_map != map_mics.end(); ii_map++)
				vec_mics.push_back(*ii_map);

			// NEW RANDOMISATION (better than the old one)
			nr_swaps = 0;
			for (int ptr_a = 0; ptr_a < (vec_mics.size() - 1); ptr_a++)
			{
				std::pair<std::string, int> tmp;
				int ptr_b = ROUND(rng.unif(ptr_a, vec_mics.size() - 1));
				if ( (ptr_b <= ptr_a) || (ptr_b >= vec_mics.size()) )
					continue;
				nr_swaps++;
				tmp = vec_mics[ptr_a];
				vec_mics[ptr_a] = vec_mics[ptr_b];
				vec_mics[ptr_b] = tmp;
			}

			// Divide micrographs into halves
			map_mics.clear();
			nr_segments_subset1 = nr_segments_subset2 = 0;
			for (int ii = 0; ii < vec_mics.size(); ii++)
			{
				if (nr_segments_subset1 < nr_segments_subset2)
				{
					nr_segments_subset1 += vec_mics[ii].second;
					vec_mics[ii].second = 1;
				}
				else
				{
					nr_segments_subset2 += vec_mics[ii].second;
					vec_mics[ii].second = 2;
				}
				map_mics.insert(vec_mics[ii]);
			}

			for (long int part_id = 0; part_id < particles.size(); part_id++)
			{
				// Get name of micrograph of the first image in this particle
				mic_name = getMicrographName(part_id);
				if (divide_according_to_helical_tube_id)
				{
					MDimg.getValue(EMDL_PARTICLE_HELICAL_TUBE_ID, helical_tube_id, part_id);
					if (helical_tube_id < 1)
						REPORT_ERROR("ERROR Experiment::divideParticlesInRandomHalves: Helical tube ID should be positive integer!");
					mic_name += std::string("_TUBEID_");
					mic_name += std::string(integerToString(helical_tube_id));
				}
				particles[part_id].random_subset = map_mics[mic_name];
			}
		}
		else
		{
			for (long int part_id = 0; part_id < particles.size(); part_id++)
			{
				int random_subset = rng.next() % 2 + 1;
				particles[part_id].random_subset = random_subset; // randomly 1 or 2
			}
		}

		// Now that random subsets have been assigned, count the number of particles in each subset and set new labels in entire MDimg
		for (long int part_id = 0; part_id < particles.size(); part_id++)
		{
			int random_subset = getRandomSubset(part_id);

			if (random_subset == 1)
				nr_particles_subset1++;
			else if (random_subset == 2)
				nr_particles_subset2++;
			else
				REPORT_ERROR("ERROR Experiment::divideParticlesInRandomHalves: invalid number for random subset (i.e. not 1 or 2): " + integerToString(random_subset));

            MDimg.setValue(EMDL_PARTICLE_RANDOM_SUBSET, random_subset, part_id);
		}
	}

	if (nr_particles_subset2 == 0 || nr_particles_subset1 == 0)
		REPORT_ERROR("ERROR: one of your half sets has no segments. Is rlnRandomSubset set to 1 or 2 in your particles STAR file? Or in case you're doing helical, half-sets are always per-filament, so provide at least 2 filaments.");

	std::stable_sort(sorted_idx.begin(), sorted_idx.end(), compareRandomSubsetParticles(particles));

}

void Experiment::randomiseParticlesOrder(int seed, bool do_split_random_halves, int subsets_size)
{
	//This static flag is for only randomize once
	static bool randomised = false;
	const bool doing_subset = 0 < subsets_size && subsets_size < numberOfParticles() ;
	if (!randomised || doing_subset)
	{
		std::mt19937 rng(seed);

		if (do_split_random_halves)
		{
			std::stable_sort(sorted_idx.begin(), sorted_idx.end(), compareRandomSubsetParticles(particles));

			// sanity check
			long int nr_half1 = 0, nr_half2 = 0;
			for (long int i = 0; i < particles.size(); i++)
			{
				const int random_subset = particles[i].random_subset;
				if (random_subset == 1)
					nr_half1++;
				else if (random_subset == 2)
					nr_half2++;
				else
					REPORT_ERROR("ERROR Experiment::randomiseParticlesOrder: invalid number for random subset (i.e. not 1 or 2): " + integerToString(random_subset));
			}

			if (nr_half1 != nr_particles_subset1)
				REPORT_ERROR("ERROR Experiment::randomiseParticlesOrder: invalid half1 size:" + integerToString(nr_half1) + " != " + integerToString(nr_particles_subset1));
			if (nr_half2 != nr_particles_subset2)
				REPORT_ERROR("ERROR Experiment::randomiseParticlesOrder: invalid half2 size:" + integerToString(nr_half2) + " != " + integerToString(nr_particles_subset2));

			// Randomise the two particle lists
			std::shuffle(sorted_idx.begin(), sorted_idx.begin() + nr_half1, rng);
			std::shuffle(sorted_idx.begin() + nr_half1, sorted_idx.end(), rng);

			// Make sure the particles are sorted on their optics_group.
			// Otherwise CudaFFT re-calculation of plans every time image size changes slows down things a lot!
			long max_nr1 = doing_subset ? subsets_size : nr_half1;
			long max_nr2 = doing_subset ? subsets_size : nr_half2;
			std::stable_sort(sorted_idx.begin(), sorted_idx.begin() + max_nr1, compareOpticsGroupsParticles(particles));
			std::stable_sort(sorted_idx.begin() + nr_half1, sorted_idx.begin() + nr_half1 + max_nr2, compareOpticsGroupsParticles(particles));
		}
		else
		{
			// Just randomise the entire vector
			std::shuffle(sorted_idx.begin(), sorted_idx.end(), rng);

			// Make sure the particles are sorted on their optics_group.
			// Otherwise CudaFFT re-calculation of plans every time image size changes slows down things a lot!
			long max_nr = doing_subset ? subsets_size : numberOfParticles();
 			std::stable_sort(sorted_idx.begin(), sorted_idx.begin() + max_nr, compareOpticsGroupsParticles(particles));
		}

		randomised = true;
	}
}

void Experiment::initialiseBodies(int _nr_bodies)
{
	if (_nr_bodies < 2)
	{
		return;
	}
	else
	{
		nr_bodies = _nr_bodies;
		MetaDataTable MDbody;
		MDbody.setIsList(false);
		bool is_3d = (MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Z));
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDimg)
		{
			MDbody.addObject();
			RFLOAT norm, zero=0., ninety=90.;
			MDimg.getValue(EMDL_IMAGE_NORM_CORRECTION, norm);
			MDbody.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, zero);
			MDbody.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, zero);
			MDbody.setValue(EMDL_ORIENT_ROT, zero);
			MDbody.setValue(EMDL_ORIENT_TILT, ninety);
			MDbody.setValue(EMDL_ORIENT_PSI, zero);
			MDbody.setValue(EMDL_IMAGE_NORM_CORRECTION, norm);
			if (is_3d)
			{
				MDbody.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zero);
			}
		}
		// Now just fill all bodies with that MDbody
		MDbodies.resize(nr_bodies, MDbody);
		for (int ibody = 0; ibody < nr_bodies; ibody++)
		{
			std::string tablename = "images_body_" + integerToString(ibody+1);
			MDbodies[ibody].setName(tablename);
		}
	}
}

bool Experiment::getImageNameOnScratch(long int part_id, FileName &fn_img, bool is_ctf_image)
{
	int optics_group = getOpticsGroup(part_id);
    //TODO: move optics_group_id to particle, not image!!!!
	long int my_id = particles[part_id].optics_group_id;

    //REPORT_ERROR("DEBUG: STILL NEED TO ACCOUNT FOR MULTIPLE IMAGES PER PARTICLE HEREE!!!!!! UNFINISHED CODE....");

#ifdef DEBUG_SCRATCH
	std::cerr << "part_id = " << part_id << " img_id = " << img_id << " my_id = " << my_id << " nr_parts_on_scratch[" << optics_group << "] = " << nr_parts_on_scratch[optics_group] << std::endl;
#endif

	// Safe lazy scratch: return true ONLY after the slot has been completely written (state == 2)
	if (lazy_scratch && lazy_scratch->active)
	{
		if (is_ctf_image || is_3D || is_tomo)
			return false;
		if (optics_group < 0 || optics_group >= (int)lazy_scratch->nr_slots.size())
			return false;
		if (my_id < 0 || my_id >= lazy_scratch->nr_slots[optics_group])
			return false;
		if (lazy_scratch->lazy_slot_state[optics_group][my_id].load(std::memory_order_acquire) != 2)
			return false;
		fn_img.compose(my_id + 1, lazy_scratch->out_mrcs_names[optics_group]);
		return true;
	}

	if (fn_scratch != "" && my_id < nr_parts_on_scratch[optics_group])
	{
		if (is_3D)
		{
			if (is_ctf_image)
				fn_img = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particle_ctf" + integerToString(my_id+1)+".mrc";
			else
				fn_img = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particle" + integerToString(my_id+1)+".mrc";
		}
        else if (is_tomo)
        {
            fn_img = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particle" + integerToString(my_id+1)+".mrcs";
        }
		else
		{
			// Write different optics groups into different stacks, as sizes might be different
			FileName fn_tmp = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particles.mrcs";
			fn_img.compose(my_id+1, fn_tmp);
		}

#ifdef DEBUG_SCRATCH
		std::cerr << "getImageNameOnScratch: " << particles[part_id].name << " is cached at " << fn_img << std::endl;
#endif
		return true;
	}
	else
	{
		return false;
	}
}

void Experiment::setScratchDirectory(FileName _fn_scratch, bool do_reuse_scratch, int verb)
{
	// Make sure fn_scratch ends with a slash
	if (_fn_scratch[_fn_scratch.length()-1] != '/')
		_fn_scratch += '/';
	fn_scratch = _fn_scratch + "relion_volatile/";

	if (do_reuse_scratch)
	{
		nr_parts_on_scratch.resize(numberOfOpticsGroups(), 0);
		for (int optics_group = 0; optics_group < numberOfOpticsGroups(); optics_group++)
		{
			if (is_3D)
			{
				FileName fn_tmp = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particle*.mrc";
				std::vector<FileName> fn_all;
				fn_tmp.globFiles(fn_all, true);
				nr_parts_on_scratch[optics_group] = fn_all.size();

			}
			else
			{
				FileName fn_tmp = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particles.mrcs";
				if (exists(fn_tmp))
				{
					Image<RFLOAT> Itmp;
					Itmp.read(fn_tmp, false);
					nr_parts_on_scratch[optics_group] = NSIZE(Itmp());
				}
#ifdef DEBUG_SCRATCH
				if (verb > 0)
					std::cerr << " optics_group= " << (optics_group + 1) << " nr_parts_on_scratch[optics_group]= " << nr_parts_on_scratch[optics_group] << std::endl;
#endif
			}
		}
	}
}

FileName Experiment::initialiseScratchLock(FileName _fn_scratch, FileName _fn_out)
{
	// Get a unique lockname for this run
	int uniqnr = rand() % 100000;
	FileName fn_uniq = _fn_out;
	fn_uniq.replaceAllSubstrings("/", "_");
	fn_uniq += "_lock" + integerToString(uniqnr);
	FileName fn_lock = fn_scratch + fn_uniq;

	if (exists(fn_lock))
		remove(fn_lock.c_str());

	return fn_lock;
}

bool Experiment::prepareScratchDirectory(FileName _fn_scratch, FileName fn_lock)
{
	if (fn_lock != "" && exists(fn_lock))
	{
		// Still measure how much free space there is
		struct statvfs vfs;
		if (statvfs(_fn_scratch.c_str(), &vfs) == 0)
		{
			const double bsz = (vfs.f_frsize > 0) ? (double)vfs.f_frsize : (double)vfs.f_bsize;
			free_space_Gb = (RFLOAT)((bsz * (double)vfs.f_bavail) / (1024.0 * 1024.0 * 1024.0));
		}

		return false;
	}
	else
	{
		// Wipe the directory clean and make a new one
		std::string command;
		deleteDataOnScratch();

		// Make the scratch directory with write permissions
		command = "install -d -m 0777 " + fn_scratch;
		if (system(command.c_str()))
			REPORT_ERROR("ERROR: cannot execute: " + command);

		// Touch the lock file
		if(fn_lock != "")
		{
			touch(fn_lock);
			command = "chmod 0777 " + fn_lock;
			if (system(command.c_str()))
				REPORT_ERROR("ERROR: cannot execute: " + command);
		}

		// Measure how much free space there is
		struct statvfs vfs;
		if (statvfs(_fn_scratch.c_str(), &vfs) == 0)
		{
			const double bsz = (vfs.f_frsize > 0) ? (double)vfs.f_frsize : (double)vfs.f_bsize;
			free_space_Gb = (RFLOAT)((bsz * (double)vfs.f_bavail) / (1024.0 * 1024.0 * 1024.0));
		}
		char nodename[64] = "undefined";
		gethostname(nodename,sizeof(nodename));
		std::string myhost(nodename);
		std::cout << " + On host " << myhost << ": free scratch space = " << free_space_Gb << " Gb." << std::endl;

		return true;
	}
}

void Experiment::deleteDataOnScratch()
{
	resetLazyScratch();
	// Wipe the scratch directory
	if (fn_scratch != "" && exists(fn_scratch))
	{
		std::string command = " rm -rf " + fn_scratch;
		if (system(command.c_str()))
			REPORT_ERROR("ERROR: cannot execute: " + command);
	}
}

void Experiment::copyParticlesToScratch(int verb, bool do_copy, bool also_do_ctf_image, RFLOAT keep_free_scratch_Gb)
{
	// Legacy --scratch_dir / --auto_scratch staging must never double-copy into RELION_LOCAL_CACHE_DIR
	relion_cache::ScopedDisable disable_local_cache;
	// This function relies on prepareScratchDirectory() being called before!
	const long int nr_part = (long int)particles.size();
	const int nr_og = numberOfOpticsGroups();
	nr_parts_on_scratch.assign(nr_og, 0);

	const long long max_space = (free_space_Gb > keep_free_scratch_Gb)
		? static_cast<long long>((double)(free_space_Gb - keep_free_scratch_Gb) * 1024.0 * 1024.0 * 1024.0)
		: 0LL;
#ifdef DEBUG_SCRATCH
	std::cerr << " free_space_Gb = " << free_space_Gb << " GB, keep_free_scratch_Gb = " << keep_free_scratch_Gb << " GB.\n";
	std::cerr << " Max space RELION can use = " << max_space << " bytes" << std::endl;
#endif

	// Fast sorted sequential multi-threaded path for 2D single-particle stacks
	if (!is_3D && !is_tomo)
	{
		if (verb > 0 && do_copy)
		{
			std::cout << " Copying particles to scratch directory: " << fn_scratch << std::endl;
			init_progress_bar(nr_part);
		}

		std::vector<long long> one_part_space_per_og(nr_og, 0);
		std::vector<bool> og_probed(nr_og, false);
		std::vector<long int> target_nr_parts_on_scratch(nr_og, 0);
		std::vector<long int> og_first_part_id(nr_og, -1);

		struct ScratchCopyTask
		{
			long int part_id;
			int og;
			long int dst_slot;
		};
		std::vector<ScratchCopyTask> tasks;
		if (do_copy)
			tasks.reserve((size_t)nr_part);

		long long used_space = 0;
		long int total_nr_parts_on_scratch = 0;

		// Pre-pass: determine exact per-OG particle sizes and scratch capacity while
		// strictly preserving dst_slot == particles[part_id].optics_group_id (even with duplicates/sym-expansion).
		for (long int part_id = 0; part_id < nr_part; part_id++)
		{
			const int og = particles[part_id].optics_group;
			if (do_copy && !og_probed[og])
			{
				Image<RFLOAT> tmp;
				tmp.read(particles[part_id].name, false); // header only
				if (ZSIZE(tmp()) > 1)
					REPORT_ERROR("BUG: inconsistent is_3D values!");
				one_part_space_per_og[og] = (long long)NZYXSIZE(tmp()) * (long long)sizeof(float);
				og_probed[og] = true;
			}

			if (do_copy)
			{
				used_space += one_part_space_per_og[og];
				if (used_space > max_space)
				{
					char nodename[64] = "undefined";
					gethostname(nodename, sizeof(nodename));
					std::string myhost(nodename);
					std::cerr << " Warning: scratch space full on " << myhost << ". Remaining "
					          << nr_part - total_nr_parts_on_scratch
					          << " particles will be read from where they were." << std::endl;
					break;
				}
				const long int dst_slot = particles[part_id].optics_group_id;
				if (dst_slot == 0)
					og_first_part_id[og] = part_id;
				else
					tasks.push_back({part_id, og, dst_slot});
			}

			target_nr_parts_on_scratch[og]++;
			total_nr_parts_on_scratch++;
		}

		if (!do_copy)
		{
			nr_parts_on_scratch = target_nr_parts_on_scratch;
			if (verb)
			{
				for (int i = 0; i < (int)nr_parts_on_scratch.size(); i++)
					std::cout << " For optics_group " << (i + 1) << ", there are " << nr_parts_on_scratch[i] << " particles on the scratch disk." << std::endl;
			}
			return;
		}

		// Open & preallocate one output .mrcs per non-empty optics group
		std::vector<int> out_fds(nr_og, -1);
		std::vector<FileName> out_mrcs_names(nr_og);
		std::vector<size_t> og_slice_bytes(nr_og, 0);
		std::vector<int> og_nx(nr_og, 0), og_ny(nr_og, 0);
		struct OutFdGuard
		{
			std::vector<int> &fds;
			~OutFdGuard()
			{
				for (size_t i = 0; i < fds.size(); i++)
				{
					if (fds[i] >= 0) { ::close(fds[i]); fds[i] = -1; }
				}
			}
		} out_fd_guard{out_fds};

		long int first_slices_written = 0;
		for (int og = 0; og < nr_og; og++)
		{
			if (target_nr_parts_on_scratch[og] <= 0)
				continue;

			const long int first_pid = og_first_part_id[og];
			if (first_pid < 0)
				REPORT_ERROR("BUG: missing slice-0 particle for optics group " + integerToString(og + 1));

			Image<RFLOAT> img0;
			img0.read(particles[first_pid].name);
			FileName fn_out_stack = fn_scratch + "opticsgroup" + integerToString(og + 1) + "_particles.mrcs";
			FileName fn_new;
			fn_new.compose(1, fn_out_stack);
			img0.write(fn_new, -1, false, WRITE_OVERWRITE);

			out_mrcs_names[og] = fn_out_stack;
			og_nx[og] = XSIZE(img0());
			og_ny[og] = YSIZE(img0());
			og_slice_bytes[og] = (size_t)NZYXSIZE(img0()) * sizeof(float);
			first_slices_written++;

			if (target_nr_parts_on_scratch[og] > 1)
			{
				int fd = ::open(fn_out_stack.c_str(), O_RDWR);
				if (fd < 0)
					REPORT_ERROR("ERROR: cannot open scratch stack for streaming: " + fn_out_stack);
				out_fds[og] = fd;

				const off_t total_file_bytes = static_cast<off_t>(1024)
				                             + static_cast<off_t>(target_nr_parts_on_scratch[og]) * static_cast<off_t>(og_slice_bytes[og]);
#if defined(_POSIX_ADVISORY_INFO) || defined(__linux__)
				if (::posix_fallocate(fd, 0, total_file_bytes) != 0)
				{
					if (::ftruncate(fd, total_file_bytes) != 0)
						REPORT_ERROR("ERROR: failed preallocating scratch stack: " + fn_out_stack);
				}
#else
				if (::ftruncate(fd, total_file_bytes) != 0)
					REPORT_ERROR("ERROR: failed preallocating scratch stack: " + fn_out_stack);
#endif
			}
		}

		// Group remaining tasks by source stack and sort each stack by ascending slice index
		struct StackWorkGroup
		{
			FileName fn_stack;
			std::vector<MrcsFastReader::SliceRequest> reqs;
		};
		std::unordered_map<std::string, size_t> stack_to_idx;
		std::vector<StackWorkGroup> stack_groups;
		std::vector<size_t> fallback_task_indices;

		for (size_t t = 0; t < tasks.size(); t++)
		{
			long int imgno = 0;
			FileName fn_stack;
			particles[tasks[t].part_id].name.decompose(imgno, fn_stack);
			if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
			{
				auto it = stack_to_idx.find(fn_stack);
				size_t gidx;
				if (it == stack_to_idx.end())
				{
					gidx = stack_groups.size();
					stack_to_idx[fn_stack] = gidx;
					stack_groups.push_back(StackWorkGroup{fn_stack, {}});
				}
				else
				{
					gidx = it->second;
				}
				stack_groups[gidx].reqs.push_back(MrcsFastReader::SliceRequest{imgno - 1, t});
			}
			else
			{
				fallback_task_indices.push_back(t);
			}
		}

		std::sort(stack_groups.begin(), stack_groups.end(),
			[](const StackWorkGroup &a, const StackWorkGroup &b) { return a.fn_stack < b.fn_stack; });
		for (size_t g = 0; g < stack_groups.size(); g++)
		{
			std::sort(stack_groups[g].reqs.begin(), stack_groups[g].reqs.end(),
				[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
					return (a.slice_idx != b.slice_idx) ? (a.slice_idx < b.slice_idx) : (a.dst_index < b.dst_index);
				});
		}

		int n_readers = 4;
		if (const char *env_thr = std::getenv("RELION_SCRATCH_READER_THREADS"))
		{
			int v = std::atoi(env_thr);
			if (v >= 1 && v <= 16)
				n_readers = v;
		}
		if ((size_t)n_readers > stack_groups.size())
			n_readers = std::max(1, (int)stack_groups.size());

		std::atomic<size_t> next_group{0};
		std::atomic<long int> done_count{first_slices_written};
		std::atomic<bool> aborted{false};
		std::atomic<bool> had_error{false};
		std::atomic<int> active_workers{n_readers};
		std::mutex state_mtx;
		std::string err_msg;
		std::exception_ptr worker_exc = nullptr;
		std::vector<size_t> fallback_groups;

		auto worker_fn = [&]()
		{
			relion_cache::ScopedDisable worker_disable_local_cache;
			try
			{
			std::vector<uint8_t> raw_buf;
			std::vector<float> float_buf;
			while (!aborted.load(std::memory_order_relaxed))
			{
				const size_t gidx = next_group.fetch_add(1, std::memory_order_relaxed);
				if (gidx >= stack_groups.size())
					break;

				const StackWorkGroup &grp = stack_groups[gidx];
				bool write_error = false;
				bool was_aborted = false;
				std::string local_err;

				bool ok = MrcsFastReader::readSortedStackRaw(
					grp.fn_stack,
					grp.reqs,
					raw_buf,
					[&](size_t task_idx, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
					{
						if (aborted.load(std::memory_order_relaxed))
						{
							was_aborted = true;
							return false;
						}
						const ScratchCopyTask &tk = tasks[task_idx];
						if (meta.nx != og_nx[tk.og] || meta.ny != og_ny[tk.og])
							return false; // fallback to fImageHandler for unusual mismatch

						const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
						const size_t sbytes = og_slice_bytes[tk.og];
						const off_t dst_off = static_cast<off_t>(1024)
						                    + static_cast<off_t>(tk.dst_slot) * static_cast<off_t>(sbytes);
						const void *src_ptr = NULL;
						if (meta.mode == 2 && !meta.swap)
						{
							src_ptr = raw_slice;
						}
						else
						{
							if (float_buf.size() < npix)
								float_buf.resize(npix);
							MrcsFastReader::decodeSlice<float>(raw_slice, npix, meta.mode, meta.swap, float_buf.data());
							src_ptr = float_buf.data();
						}

						if (!MrcsFastReader::pwriteFull(out_fds[tk.og], src_ptr, sbytes, dst_off))
						{
							write_error = true;
							local_err = "ERROR: failed writing particle to scratch stack: " + out_mrcs_names[tk.og];
							return false;
						}
						done_count.fetch_add(1, std::memory_order_relaxed);
						return true;
					},
					/*advise_dontneed=*/true);

				if (write_error)
				{
					std::lock_guard<std::mutex> lk(state_mtx);
					if (!had_error.load())
					{
						err_msg = local_err;
						had_error.store(true);
					}
					aborted.store(true);
					break;
				}
				if (!ok && !was_aborted && !aborted.load(std::memory_order_relaxed))
				{
					std::lock_guard<std::mutex> lk(state_mtx);
					fallback_groups.push_back(gidx);
				}
			}
			}
			catch (...)
			{
				std::lock_guard<std::mutex> lk(state_mtx);
				if (!worker_exc)
					worker_exc = std::current_exception();
				aborted.store(true, std::memory_order_relaxed);
			}
			active_workers.fetch_sub(1, std::memory_order_release);
		};

		if (!stack_groups.empty())
		{
			std::vector<std::thread> workers;
			workers.reserve((size_t)n_readers);
			for (int t = 0; t < n_readers; t++)
				workers.emplace_back(worker_fn);

			const long int barstep = XMIPP_MAX(1, nr_part / 60);
			long int last_bar = 0;
			while (active_workers.load(std::memory_order_acquire) > 0)
			{
				if (pipeline_control_check_abort_job())
					aborted.store(true, std::memory_order_relaxed);

				const long int cur = done_count.load(std::memory_order_relaxed);
				if (verb > 0 && cur - last_bar >= barstep)
				{
					last_bar = cur;
					progress_bar(cur);
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(50));
			}

			for (size_t t = 0; t < workers.size(); t++)
				workers[t].join();
		}

		if (worker_exc)
		{
			for (int og = 0; og < nr_og; og++)
			{
				if (out_fds[og] >= 0) { ::close(out_fds[og]); out_fds[og] = -1; }
			}
			std::rethrow_exception(worker_exc);
		}

		if (had_error.load())
		{
			for (int og = 0; og < nr_og; og++)
			{
				if (out_fds[og] >= 0) { ::close(out_fds[og]); out_fds[og] = -1; }
			}
			REPORT_ERROR(err_msg);
		}

		if (aborted.load())
		{
			for (int og = 0; og < nr_og; og++)
			{
				if (out_fds[og] >= 0) { ::close(out_fds[og]); out_fds[og] = -1; }
			}
			exit(RELION_EXIT_ABORTED);
		}

		// Serial fallback via fImageHandler for any non-MRC/unsupported stacks
		for (size_t fi = 0; fi < fallback_groups.size(); fi++)
		{
			const StackWorkGroup &grp = stack_groups[fallback_groups[fi]];
			for (size_t r = 0; r < grp.reqs.size(); r++)
				fallback_task_indices.push_back(grp.reqs[r].dst_index);
		}
		if (!fallback_task_indices.empty())
		{
			fImageHandler hFile;
			FileName fn_open_stack = "";
			std::vector<float> float_buf;
			for (size_t k = 0; k < fallback_task_indices.size(); k++)
			{
				if (k % 100 == 0 && pipeline_control_check_abort_job())
				{
					for (int og = 0; og < nr_og; og++)
					{
						if (out_fds[og] >= 0) { ::close(out_fds[og]); out_fds[og] = -1; }
					}
					exit(RELION_EXIT_ABORTED);
				}
				const ScratchCopyTask &tk = tasks[fallback_task_indices[k]];
				const FileName &fn_img = particles[tk.part_id].name;
				long int imgno = 0;
				FileName fn_stack;
				fn_img.decompose(imgno, fn_stack);
				if (fn_stack != fn_open_stack)
				{
					hFile.openFile(fn_stack, WRITE_READONLY);
					fn_open_stack = fn_stack;
				}
				Image<RFLOAT> img;
				img.readFromOpenFile(fn_img, hFile, -1, false);
				const size_t npix = (size_t)NZYXSIZE(img());
				if (XSIZE(img()) != og_nx[tk.og] || YSIZE(img()) != og_ny[tk.og] || npix * sizeof(float) != og_slice_bytes[tk.og])
				{
					REPORT_ERROR("ERROR: particle image dimensions mismatch optics group box size in copyParticlesToScratch for " + fn_img);
				}
				if (float_buf.size() < npix)
					float_buf.resize(npix);
				const RFLOAT *src_p = MULTIDIM_ARRAY(img());
				for (size_t p = 0; p < npix; p++)
					float_buf[p] = static_cast<float>(src_p[p]);
				const off_t dst_off = static_cast<off_t>(1024)
				                    + static_cast<off_t>(tk.dst_slot) * static_cast<off_t>(og_slice_bytes[tk.og]);
				if (!MrcsFastReader::pwriteFull(out_fds[tk.og], float_buf.data(), og_slice_bytes[tk.og], dst_off))
					REPORT_ERROR("ERROR: failed writing fallback particle to scratch stack: " + out_mrcs_names[tk.og]);
			}
		}

		// Finalize MRC2014 headers (nz, mz, c) and close FDs
		for (int og = 0; og < nr_og; og++)
		{
			if (out_fds[og] >= 0)
			{
				if (target_nr_parts_on_scratch[og] > 1)
				{
					static_assert(sizeof(int32_t) == 4 && sizeof(float) == 4, "MRC2014 header requires 32-bit int32_t and float");
					int32_t hdr_words[13];
					if (!MrcsFastReader::preadFull(out_fds[og], hdr_words, sizeof(hdr_words), 0))
						REPORT_ERROR("ERROR: failed reading MRC header on scratch stack: " + out_mrcs_names[og]);
					const int32_t new_nz = static_cast<int32_t>(target_nr_parts_on_scratch[og]);
					float old_c;
					std::memcpy(&old_c, &hdr_words[12], sizeof(float));
					float new_c = (hdr_words[2] > 0) ? (old_c * ((float)new_nz / (float)hdr_words[2])) : (float)new_nz;
					hdr_words[2] = new_nz;
					hdr_words[9] = new_nz;
					std::memcpy(&hdr_words[12], &new_c, sizeof(float));
					if (!MrcsFastReader::pwriteFull(out_fds[og], hdr_words, sizeof(hdr_words), 0))
						REPORT_ERROR("ERROR: failed updating MRC header on scratch stack: " + out_mrcs_names[og]);
				}
				::close(out_fds[og]);
				out_fds[og] = -1;
			}
		}

		nr_parts_on_scratch = target_nr_parts_on_scratch;

		if (verb)
		{
			progress_bar(nr_part);
			for (int i = 0; i < (int)nr_parts_on_scratch.size(); i++)
				std::cout << " For optics_group " << (i + 1) << ", there are " << nr_parts_on_scratch[i] << " particles on the scratch disk." << std::endl;
		}

		if (do_copy && total_nr_parts_on_scratch > 1)
		{
			std::string command = " chmod -R 777 " + fn_scratch + "/";
			if (system(command.c_str()))
				REPORT_ERROR("ERROR in executing: " + command);
		}
		return;
	}

	// Serial path for 3D subtomograms and 2D tilt-series stacks (with fixed per-OG particle space)
	int barstep = XMIPP_MAX(1, nr_part / 60);
	if (verb > 0 && do_copy)
	{
		std::cout << " Copying particles to scratch directory: " << fn_scratch << std::endl;
		init_progress_bar(nr_part);
	}

	std::vector<long long> one_part_space_per_og(nr_og, 0);
	long long used_space = 0;
	long int total_nr_parts_on_scratch = 0;
	const int check_abort_frequency = 100;

	for (long int part_id = 0; part_id < nr_part; part_id++)
	{
		if (part_id % check_abort_frequency == 0 && pipeline_control_check_abort_job())
			exit(RELION_EXIT_ABORTED);

		FileName fn_new;
		Image<RFLOAT> img;
		FileName fn_img = particles[part_id].name;
		int optics_group = particles[part_id].optics_group;

		if (nr_parts_on_scratch[optics_group] == 0)
		{
			Image<RFLOAT> tmp;
			tmp.read(fn_img, false);
			long long ops = (long long)NZYXSIZE(tmp()) * (long long)sizeof(float);
			bool myis3D = (ZSIZE(tmp()) > 1);
			if (myis3D != is_3D)
				REPORT_ERROR("BUG: inconsistent is_3D values!");
			if (is_3D || is_tomo) ops += 1024;
			if (is_3D)
			{
				also_do_ctf_image = MDimg.containsLabel(EMDL_CTF_IMAGE);
				if (also_do_ctf_image)
					ops *= 2;
			}
			one_part_space_per_og[optics_group] = ops;
		}

		if (do_copy)
		{
			used_space += one_part_space_per_og[optics_group];
			if (used_space > max_space)
			{
				char nodename[64] = "undefined";
				gethostname(nodename, sizeof(nodename));
				std::string myhost(nodename);
				std::cerr << " Warning: scratch space full on " << myhost << ". Remaining "
				          << nr_part - total_nr_parts_on_scratch
				          << " particles will be read from where they were." << std::endl;
				break;
			}

			if (is_3D)
			{
				img.read(fn_img);
				fn_new = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particle" + integerToString(nr_parts_on_scratch[optics_group]+1)+".mrc";
				img.write(fn_new);
				if (also_do_ctf_image)
				{
					FileName fn_ctf;
					MDimg.getValue(EMDL_CTF_IMAGE, fn_ctf, part_id);
					img.read(fn_ctf);
					fn_new = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particle_ctf" + integerToString(nr_parts_on_scratch[optics_group]+1)+".mrc";
					img.write(fn_new);
				}
			}
			else
			{
				img.read(fn_img);
				fn_new = fn_scratch + "opticsgroup" + integerToString(optics_group+1) + "_particle" + integerToString(nr_parts_on_scratch[optics_group]+1)+".mrcs";
				img.write(fn_new);
			}
		}

		nr_parts_on_scratch[optics_group]++;
		total_nr_parts_on_scratch++;

		if (verb > 0 && do_copy && total_nr_parts_on_scratch % barstep == 0)
			progress_bar(total_nr_parts_on_scratch);
	}

	if (verb)
	{
		if (do_copy)
			progress_bar(nr_part);
		for (int i = 0; i < (int)nr_parts_on_scratch.size(); i++)
		{
			std::cout << " For optics_group " << (i + 1) << ", there are " << nr_parts_on_scratch[i] << " particles on the scratch disk." << std::endl;
		}
	}

	if (do_copy && total_nr_parts_on_scratch > 1)
	{
		std::string command = " chmod -R 777 " + fn_scratch + "/";
		if (system(command.c_str()))
			REPORT_ERROR("ERROR in executing: " + command);
	}
}

bool Experiment::enableLazyScratch(FileName _fn_scratch, RFLOAT keep_free_scratch_Gb, int verb)
{
	resetLazyScratch();

	if (is_3D || is_tomo || _fn_scratch.empty())
		return false;

	const long int nr_part = (long int)particles.size();
	const int nr_og = numberOfOpticsGroups();
	if (nr_part <= 0 || nr_og <= 0)
		return false;

	FileName base_dir = _fn_scratch;
	if (base_dir[base_dir.length() - 1] != '/')
		base_dir += '/';
	const std::string vol_suffix = "relion_volatile/";
	if (base_dir.length() >= vol_suffix.length() &&
	    base_dir.substr(base_dir.length() - vol_suffix.length()) == vol_suffix)
	{
		fn_scratch = base_dir;
	}
	else
	{
		fn_scratch = base_dir + vol_suffix;
	}

	if (!exists(fn_scratch))
	{
		std::string command = "install -d -m 0777 " + fn_scratch;
		if (system(command.c_str()))
			return false;
	}

	struct statvfs vfs;
	if (statvfs(fn_scratch.c_str(), &vfs) == 0)
	{
		const double bsz = (vfs.f_frsize > 0) ? (double)vfs.f_frsize : (double)vfs.f_bsize;
		free_space_Gb = (RFLOAT)((bsz * (double)vfs.f_bavail) / (1024.0 * 1024.0 * 1024.0));
	}

	const long long max_space = (free_space_Gb > keep_free_scratch_Gb)
		? static_cast<long long>((double)(free_space_Gb - keep_free_scratch_Gb) * 1024.0 * 1024.0 * 1024.0)
		: 0LL;
	if (max_space <= 0LL)
		return false;

	std::vector<long long> one_part_space_per_og(nr_og, 0);
	std::vector<bool> og_probed(nr_og, false);
	std::vector<int> og_nx(nr_og, 0), og_ny(nr_og, 0);
	std::vector<float> og_angpix(nr_og, 1.0f);
	std::vector<long int> target_nr_parts_on_scratch(nr_og, 0);

	long long used_space = 0;
	long int total_nr_parts_on_scratch = 0;

	for (long int part_id = 0; part_id < nr_part; part_id++)
	{
		const int og = particles[part_id].optics_group;
		if (og < 0 || og >= nr_og)
			return false;

		if (!og_probed[og])
		{
			Image<RFLOAT> tmp;
			tmp.read(particles[part_id].name, false); // header only
			if (ZSIZE(tmp()) > 1)
				return false;
			const int nx = (int)XSIZE(tmp());
			const int ny = (int)YSIZE(tmp());
			if (nx <= 0 || ny <= 0)
				return false;
			og_nx[og] = nx;
			og_ny[og] = ny;
			const RFLOAT sr = tmp.samplingRateX();
			const RFLOAT og_sr = getOpticsPixelSize(og);
			og_angpix[og] = (sr > 0.) ? (float)sr : ((og_sr > 0.) ? (float)og_sr : 1.0f);
			one_part_space_per_og[og] = (long long)nx * (long long)ny * (long long)sizeof(float);
			og_probed[og] = true;
		}

		const long int dst_slot = particles[part_id].optics_group_id;
		if (dst_slot < 0 || dst_slot >= (long int)std::numeric_limits<int32_t>::max())
			break;

		// Ensure slot indices stay contiguous [0, target_nr_parts_on_scratch[og])
		if (dst_slot != target_nr_parts_on_scratch[og])
			return false;

		const long long add_bytes = one_part_space_per_og[og] + ((target_nr_parts_on_scratch[og] == 0) ? 1024LL : 0LL);
		used_space += add_bytes;
		if (used_space > max_space)
		{
			if (verb > 0)
			{
				char nodename[64] = "undefined";
				gethostname(nodename, sizeof(nodename));
				std::cerr << " Warning: scratch space limit reached for lazy scratch on " << nodename
				          << ". Remaining " << (nr_part - total_nr_parts_on_scratch)
				          << " particles will be read from where they were." << std::endl;
			}
			break;
		}

		target_nr_parts_on_scratch[og]++;
		total_nr_parts_on_scratch++;
	}

	if (total_nr_parts_on_scratch <= 0)
		return false;

	auto state = std::make_shared<LazyScratchState>();
	state->nr_slots = target_nr_parts_on_scratch;
	state->lazy_slot_state.resize(nr_og);
	state->out_fds.assign(nr_og, -1);
	state->out_mrcs_names.resize(nr_og);
	state->og_slice_bytes.assign(nr_og, 0);
	state->og_nx = og_nx;
	state->og_ny = og_ny;

	auto cleanupOnFailure = [&]()
	{
		for (int og = 0; og < nr_og; og++)
		{
			if (state->out_fds[og] >= 0)
			{
				::close(state->out_fds[og]);
				state->out_fds[og] = -1;
			}
			if (!state->out_mrcs_names[og].empty())
			{
				::unlink(state->out_mrcs_names[og].c_str());
			}
		}
	};

	static_assert(sizeof(int32_t) == 4 && sizeof(float) == 4, "MRC2014 header requires 32-bit int32_t and float");
	const uint16_t endian_probe = 1;
	const bool is_little_endian = (*reinterpret_cast<const uint8_t *>(&endian_probe) == 1);

	for (int og = 0; og < nr_og; og++)
	{
		const long int nslots = target_nr_parts_on_scratch[og];
		if (nslots <= 0)
			continue;

		// Distinct non-reusable filename so partially populated lazy caches never collide with --reuse_scratch
		FileName fn_out_stack = fn_scratch + "opticsgroup" + integerToString(og + 1) + "_lazy_particles.mrcs";
		int fd = ::open(fn_out_stack.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
		if (fd < 0)
		{
			cleanupOnFailure();
			return false;
		}
		state->out_fds[og] = fd;
		state->out_mrcs_names[og] = fn_out_stack;
		state->og_slice_bytes[og] = static_cast<size_t>(og_nx[og]) * static_cast<size_t>(og_ny[og]) * sizeof(float);

		// Write a valid 1024-byte MRC2014 header (nz = target_nr_parts_on_scratch[og], mode = 2) upfront
		uint8_t hdr[1024];
		std::memset(hdr, 0, sizeof(hdr));
		auto putI32 = [&](int word_idx, int32_t v) { std::memcpy(hdr + word_idx * 4, &v, 4); };
		auto putF32 = [&](int word_idx, float v) { std::memcpy(hdr + word_idx * 4, &v, 4); };

		const int32_t nx32 = static_cast<int32_t>(og_nx[og]);
		const int32_t ny32 = static_cast<int32_t>(og_ny[og]);
		const int32_t nz32 = static_cast<int32_t>(nslots);
		const float apix = og_angpix[og];

		putI32(0, nx32);                  // nx
		putI32(1, ny32);                  // ny
		putI32(2, nz32);                  // nz
		putI32(3, 2);                     // mode = 2 (32-bit float)
		putI32(7, nx32);                  // mx
		putI32(8, ny32);                  // my
		putI32(9, nz32);                  // mz
		putF32(10, nx32 * apix);          // a
		putF32(11, ny32 * apix);          // b
		putF32(12, nz32 * apix);          // c
		putF32(13, 90.0f);                // alpha
		putF32(14, 90.0f);                // beta
		putF32(15, 90.0f);                // gamma
		putI32(16, 1);                    // mapc
		putI32(17, 2);                    // mapr
		putI32(18, 3);                    // maps
		putI32(22, 0);                    // ispg = 0 (2D image stack)
		putI32(23, 0);                    // nsymbt = 0
		std::memcpy(hdr + 52 * 4, "MAP ", 4);
		if (is_little_endian)
		{
			hdr[53 * 4 + 0] = 68;
			hdr[53 * 4 + 1] = 65;
		}
		else
		{
			hdr[53 * 4 + 0] = 17;
			hdr[53 * 4 + 1] = 17;
		}

		if (!MrcsFastReader::pwriteFull(fd, hdr, sizeof(hdr), 0))
		{
			cleanupOnFailure();
			return false;
		}

		const off_t total_file_bytes = static_cast<off_t>(1024)
		                             + static_cast<off_t>(nslots) * static_cast<off_t>(state->og_slice_bytes[og]);
#if defined(_POSIX_ADVISORY_INFO) || defined(__linux__)
		if (::posix_fallocate(fd, 0, total_file_bytes) != 0)
		{
			if (::ftruncate(fd, total_file_bytes) != 0)
			{
				cleanupOnFailure();
				return false;
			}
		}
#else
		if (::ftruncate(fd, total_file_bytes) != 0)
		{
			cleanupOnFailure();
			return false;
		}
#endif

		state->lazy_slot_state[og].reset(new std::atomic<uint8_t>[static_cast<size_t>(nslots)]);
		for (long int s = 0; s < nslots; s++)
			state->lazy_slot_state[og][s].store(0, std::memory_order_relaxed);
	}

	state->active = true;
	lazy_scratch = std::move(state);
	nr_parts_on_scratch = target_nr_parts_on_scratch;

	if (verb > 0)
	{
		for (int og = 0; og < nr_og; og++)
		{
			std::cout << " + Lazy scratch enabled for optics_group " << (og + 1)
			          << ": up to " << nr_parts_on_scratch[og] << " particles on " << fn_scratch << std::endl;
		}
	}

	return true;
}

bool Experiment::ensureParticleCachedOnScratch(long int part_id, FileName &fn_out)
{
	if (!lazy_scratch || !lazy_scratch->active || is_3D || is_tomo)
		return false;
	if (part_id < 0 || part_id >= (long int)particles.size())
		return false;

	const int og = particles[part_id].optics_group;
	const long int dst_slot = particles[part_id].optics_group_id;
	if (og < 0 || og >= (int)lazy_scratch->nr_slots.size())
		return false;
	if (dst_slot < 0 || dst_slot >= lazy_scratch->nr_slots[og])
		return false;

	const int out_fd = lazy_scratch->out_fds[og];
	if (out_fd < 0)
		return false;

	std::atomic<uint8_t> &slot_state = lazy_scratch->lazy_slot_state[og][dst_slot];
	uint8_t cur = slot_state.load(std::memory_order_acquire);
	if (cur == 2)
	{
		fn_out.compose(dst_slot + 1, lazy_scratch->out_mrcs_names[og]);
		return true;
	}

	uint8_t expected = 0;
	if (!slot_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire))
	{
		while (expected == 1)
		{
			std::this_thread::yield();
			expected = slot_state.load(std::memory_order_acquire);
		}
		if (expected == 2)
		{
			fn_out.compose(dst_slot + 1, lazy_scratch->out_mrcs_names[og]);
			return true;
		}
		return false;
	}

	// RAII rollback guard: restores 1 -> 0 on any exception or early failure so waiters never livelock
	struct SlotClaimGuard
	{
		std::atomic<uint8_t> &st;
		bool committed = false;
		explicit SlotClaimGuard(std::atomic<uint8_t> &s) : st(s) {}
		~SlotClaimGuard()
		{
			if (!committed)
				st.store(0, std::memory_order_release);
		}
	} claim_guard(slot_state);

	const size_t sbytes = lazy_scratch->og_slice_bytes[og];
	const int expected_nx = lazy_scratch->og_nx[og];
	const int expected_ny = lazy_scratch->og_ny[og];
	const off_t dst_off = static_cast<off_t>(1024) + static_cast<off_t>(dst_slot) * static_cast<off_t>(sbytes);

	long int imgno = 0;
	FileName fn_stack;
	particles[part_id].name.decompose(imgno, fn_stack);

	bool wrote = false;
	bool write_failed = false;

	if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
	{
		std::vector<MrcsFastReader::SliceRequest> req(1, MrcsFastReader::SliceRequest{imgno - 1, 0});
		std::vector<uint8_t> raw_buf;
		std::vector<float> float_buf;
		wrote = MrcsFastReader::readSortedStackRaw(
			fn_stack,
			req,
			raw_buf,
			[&](size_t, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
			{
				if (meta.nx != expected_nx || meta.ny != expected_ny)
					return false;
				const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
				const void *src_ptr = NULL;
				if (meta.mode == 2 && !meta.swap)
				{
					src_ptr = raw_slice;
				}
				else
				{
					float_buf.resize(npix);
					MrcsFastReader::decodeSlice<float>(raw_slice, npix, meta.mode, meta.swap, float_buf.data());
					src_ptr = float_buf.data();
				}
				if (!MrcsFastReader::pwriteFull(out_fd, src_ptr, sbytes, dst_off))
				{
					write_failed = true;
					return false;
				}
				return true;
			},
			/*advise_dontneed=*/true,
			/*max_coalesce_bytes=*/(8ULL << 20),
			/*fd_cache=*/&lazy_scratch->src_fd_cache);
	}

	if (!wrote && !write_failed)
	{
		std::lock_guard<std::mutex> lk(lazy_scratch->fallback_io_mtx);
		Image<RFLOAT> img;
		img.read(particles[part_id].name);
		const size_t npix = static_cast<size_t>(NZYXSIZE(img()));
		if (XSIZE(img()) != expected_nx || YSIZE(img()) != expected_ny || npix * sizeof(float) != sbytes)
			return false;
		std::vector<float> float_buf(npix);
		const RFLOAT *src_p = MULTIDIM_ARRAY(img());
		for (size_t p = 0; p < npix; p++)
			float_buf[p] = static_cast<float>(src_p[p]);
		if (!MrcsFastReader::pwriteFull(out_fd, float_buf.data(), sbytes, dst_off))
			return false;
		wrote = true;
	}

	if (!wrote)
		return false;

	claim_guard.committed = true;
	slot_state.store(2, std::memory_order_release);
	fn_out.compose(dst_slot + 1, lazy_scratch->out_mrcs_names[og]);
	return true;
}

void Experiment::ensureParticlesCachedOnScratchBatch(
	const std::vector<long int> &part_ids,
	std::vector<FileName> &fns_out)
{
	const size_t n = part_ids.size();
	fns_out.resize(n);
	if (!lazy_scratch || !lazy_scratch->active || is_3D || is_tomo || n == 0)
	{
		for (size_t i = 0; i < n; i++)
		{
			const long int pid = part_ids[i];
			if (pid < 0 || pid >= (long int)particles.size())
			{
				fns_out[i] = "";
				continue;
			}
			FileName fn;
			if (!getImageNameOnScratch(pid, fn))
				fn = particles[pid].name;
			fns_out[i] = std::move(fn);
		}
		return;
	}

	std::vector<size_t> wait_indices;

	// Scope claimed slots + rollback guard BEFORE wait_indices so uncommitted slots
	// are always released (1 -> 0) before waiting on any slot (prevents self/AB-BA deadlock).
	{
	struct ClaimedItem
	{
		size_t out_idx;
		long int part_id;
		int og;
		long int dst_slot;
		std::atomic<uint8_t> *slot_state;
		bool committed;
	};

	std::vector<ClaimedItem> claimed;
	claimed.reserve(n);

	// RAII rollback guard for all claimed slots that fail to commit
	struct BatchClaimGuard
	{
		std::vector<ClaimedItem> &items;
		explicit BatchClaimGuard(std::vector<ClaimedItem> &it) : items(it) {}
		~BatchClaimGuard()
		{
			for (size_t k = 0; k < items.size(); k++)
			{
				if (!items[k].committed && items[k].slot_state != nullptr)
					items[k].slot_state->store(0, std::memory_order_release);
			}
		}
	} claim_guard(claimed);

	for (size_t i = 0; i < n; i++)
	{
		const long int pid = part_ids[i];
		if (pid < 0 || pid >= (long int)particles.size())
		{
			fns_out[i] = "";
			continue;
		}
		const int og = particles[pid].optics_group;
		const long int dst_slot = particles[pid].optics_group_id;
		if (og < 0 || og >= (int)lazy_scratch->nr_slots.size()
			|| dst_slot < 0 || dst_slot >= lazy_scratch->nr_slots[og]
			|| lazy_scratch->out_fds[og] < 0)
		{
			fns_out[i] = particles[pid].name;
			continue;
		}

		std::atomic<uint8_t> &st = lazy_scratch->lazy_slot_state[og][dst_slot];
		uint8_t cur = st.load(std::memory_order_acquire);
		if (cur == 2)
		{
			fns_out[i].compose(dst_slot + 1, lazy_scratch->out_mrcs_names[og]);
			continue;
		}
		uint8_t expected = 0;
		if (st.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire))
		{
			claimed.push_back(ClaimedItem{i, pid, og, dst_slot, &st, false});
		}
		else if (expected == 2)
		{
			fns_out[i].compose(dst_slot + 1, lazy_scratch->out_mrcs_names[og]);
		}
		else
		{
			wait_indices.push_back(i);
		}
	}

	if (!claimed.empty())
	{
		struct StackBatch
		{
			FileName fn_stack;
			std::vector<MrcsFastReader::SliceRequest> reqs; // dst_index = index into claimed[]
		};
		std::unordered_map<std::string, size_t> stack_map;
		std::vector<StackBatch> batches;
		std::vector<size_t> fallback_claimed;

		for (size_t c = 0; c < claimed.size(); c++)
		{
			long int imgno = 0;
			FileName fn_stack;
			particles[claimed[c].part_id].name.decompose(imgno, fn_stack);
			if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
			{
				auto it = stack_map.find(fn_stack);
				size_t bidx;
				if (it == stack_map.end())
				{
					bidx = batches.size();
					stack_map[fn_stack] = bidx;
					batches.push_back(StackBatch{fn_stack, {}});
				}
				else
				{
					bidx = it->second;
				}
				batches[bidx].reqs.push_back(MrcsFastReader::SliceRequest{imgno - 1, c});
			}
			else
			{
				fallback_claimed.push_back(c);
			}
		}

		std::vector<uint8_t> raw_buf;
		std::vector<float> float_buf;
		for (size_t b = 0; b < batches.size(); b++)
		{
			auto &reqs = batches[b].reqs;
			if (reqs.size() > 1)
			{
				std::sort(reqs.begin(), reqs.end(),
					[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
						return (a.slice_idx != b.slice_idx) ? (a.slice_idx < b.slice_idx) : (a.dst_index < b.dst_index);
					});
			}
			bool write_failed = false;
			bool ok = MrcsFastReader::readSortedStackRaw(
				batches[b].fn_stack,
				reqs,
				raw_buf,
				[&](size_t c_idx, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
				{
					ClaimedItem &item = claimed[c_idx];
					const int og = item.og;
					if (meta.nx != lazy_scratch->og_nx[og] || meta.ny != lazy_scratch->og_ny[og])
						return false;
					const size_t sbytes = lazy_scratch->og_slice_bytes[og];
					const off_t dst_off = static_cast<off_t>(1024) + static_cast<off_t>(item.dst_slot) * static_cast<off_t>(sbytes);
					const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
					const void *src_ptr = NULL;
					if (meta.mode == 2 && !meta.swap)
					{
						src_ptr = raw_slice;
					}
					else
					{
						float_buf.resize(npix);
						MrcsFastReader::decodeSlice<float>(raw_slice, npix, meta.mode, meta.swap, float_buf.data());
						src_ptr = float_buf.data();
					}
					if (!MrcsFastReader::pwriteFull(lazy_scratch->out_fds[og], src_ptr, sbytes, dst_off))
					{
						write_failed = true;
						return false;
					}
					item.committed = true;
					item.slot_state->store(2, std::memory_order_release);
					fns_out[item.out_idx].compose(item.dst_slot + 1, lazy_scratch->out_mrcs_names[og]);
					return true;
				},
				/*advise_dontneed=*/true,
				/*max_coalesce_bytes=*/(8ULL << 20),
				/*fd_cache=*/&lazy_scratch->src_fd_cache);

			if (!ok)
			{
				for (size_t r = 0; r < reqs.size(); r++)
				{
					const size_t c_idx = reqs[r].dst_index;
					if (!claimed[c_idx].committed)
					{
						if (write_failed)
							fns_out[claimed[c_idx].out_idx] = particles[claimed[c_idx].part_id].name;
						else
							fallback_claimed.push_back(c_idx);
					}
				}
			}
		}

		for (size_t k = 0; k < fallback_claimed.size(); k++)
		{
			ClaimedItem &item = claimed[fallback_claimed[k]];
			const int og = item.og;
			const size_t sbytes = lazy_scratch->og_slice_bytes[og];
			const off_t dst_off = static_cast<off_t>(1024) + static_cast<off_t>(item.dst_slot) * static_cast<off_t>(sbytes);
			bool wrote = false;
			{
				std::lock_guard<std::mutex> lk(lazy_scratch->fallback_io_mtx);
				Image<RFLOAT> img;
				img.read(particles[item.part_id].name);
				const size_t npix = static_cast<size_t>(NZYXSIZE(img()));
				if (XSIZE(img()) == lazy_scratch->og_nx[og] && YSIZE(img()) == lazy_scratch->og_ny[og] && npix * sizeof(float) == sbytes)
				{
					float_buf.resize(npix);
					const RFLOAT *src_p = MULTIDIM_ARRAY(img());
					for (size_t p = 0; p < npix; p++)
						float_buf[p] = static_cast<float>(src_p[p]);
					wrote = MrcsFastReader::pwriteFull(lazy_scratch->out_fds[og], float_buf.data(), sbytes, dst_off);
				}
			}
			if (wrote)
			{
				item.committed = true;
				item.slot_state->store(2, std::memory_order_release);
				fns_out[item.out_idx].compose(item.dst_slot + 1, lazy_scratch->out_mrcs_names[og]);
			}
			else
			{
				fns_out[item.out_idx] = particles[item.part_id].name;
			}
		}
	}
	} // BatchClaimGuard releases any uncommitted claimed slots before wait_indices!

	// Resolve any slots that were concurrently being filled by another thread
	for (size_t k = 0; k < wait_indices.size(); k++)
	{
		const size_t i = wait_indices[k];
		const long int pid = part_ids[i];
		FileName fn;
		if (!ensureParticleCachedOnScratch(pid, fn))
			fn = particles[pid].name;
		fns_out[i] = std::move(fn);
	}
}

uint64_t Experiment::estimateScratchBytes() const
{
	uint64_t total = 0;
	const int n_og = obsModel.numberOfOpticsGroups();
	std::vector<uint64_t> og_counts(n_og > 0 ? (size_t)n_og : 1, 0);
	for (size_t i = 0; i < particles.size(); i++)
	{
		const int og = particles[i].optics_group;
		if (og >= 0 && og < (int)og_counts.size())
			og_counts[og]++;
	}
	for (int og = 0; og < n_og; og++)
	{
		if (og_counts[og] == 0)
			continue;
		const int box = obsModel.getBoxSize(og);
		if (box <= 0)
			return 0;
		const uint64_t slice_bytes = static_cast<uint64_t>(box) * static_cast<uint64_t>(box) * sizeof(float);
		total += 1024ULL + og_counts[og] * slice_bytes;
	}
	return total;
}

void Experiment::prereadImages(int verb, int nr_reader_threads)
{
	// Legacy --preread_images loads all particles into RAM once; skip NVMe cache double-copy
	relion_cache::ScopedDisable disable_local_cache;
	const long int nr_part = (long int)particles.size();
	if (nr_part <= 0)
		return;

	if (is_tomo || is_3D)
	{
		for (long int part_id = 0; part_id < nr_part; part_id++)
		{
			Image<float> img;
			img.read(particles[part_id].name);
			particles[part_id].img = std::move(img());
		}
		return;
	}

	struct PrereadStackGroup
	{
		FileName fn_stack;
		std::vector<MrcsFastReader::SliceRequest> reqs;
	};
	std::unordered_map<std::string, size_t> stack_to_idx;
	std::vector<PrereadStackGroup> stack_groups;
	std::vector<long int> fallback_part_ids;

	for (long int part_id = 0; part_id < nr_part; part_id++)
	{
		long int imgno = 0;
		FileName fn_stack;
		particles[part_id].name.decompose(imgno, fn_stack);
		if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
		{
			auto it = stack_to_idx.find(fn_stack);
			size_t gidx;
			if (it == stack_to_idx.end())
			{
				gidx = stack_groups.size();
				stack_to_idx[fn_stack] = gidx;
				stack_groups.push_back(PrereadStackGroup{fn_stack, {}});
			}
			else
			{
				gidx = it->second;
			}
			stack_groups[gidx].reqs.push_back(MrcsFastReader::SliceRequest{imgno - 1, (size_t)part_id});
		}
		else
		{
			fallback_part_ids.push_back(part_id);
		}
	}

	std::sort(stack_groups.begin(), stack_groups.end(),
		[](const PrereadStackGroup &a, const PrereadStackGroup &b) { return a.fn_stack < b.fn_stack; });
	for (size_t g = 0; g < stack_groups.size(); g++)
	{
		std::sort(stack_groups[g].reqs.begin(), stack_groups[g].reqs.end(),
			[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
				return (a.slice_idx != b.slice_idx) ? (a.slice_idx < b.slice_idx) : (a.dst_index < b.dst_index);
			});
	}

	int n_threads = std::max(1, nr_reader_threads);
	if (const char *env_thr = std::getenv("RELION_PREREAD_THREADS"))
	{
		int v = std::atoi(env_thr);
		if (v >= 1 && v <= 16)
			n_threads = v;
	}
	if ((size_t)n_threads > stack_groups.size())
		n_threads = std::max(1, (int)stack_groups.size());

	std::atomic<size_t> next_group{0};
	std::atomic<bool> failed{false};
	std::mutex fb_mtx;
	std::exception_ptr worker_exc = nullptr;
	std::vector<size_t> fallback_groups;

	auto worker_fn = [&]()
	{
		relion_cache::ScopedDisable worker_disable_local_cache;
		try
		{
		std::vector<uint8_t> raw_buf;
		while (!failed.load(std::memory_order_relaxed))
		{
			const size_t gidx = next_group.fetch_add(1, std::memory_order_relaxed);
			if (gidx >= stack_groups.size())
				break;

			const PrereadStackGroup &grp = stack_groups[gidx];
			bool ok = MrcsFastReader::readSortedStackRaw(
				grp.fn_stack,
				grp.reqs,
				raw_buf,
				[&](size_t part_id, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
				{
					MultidimArray<float> &dst = particles[part_id].img;
					dst.resize(meta.ny, meta.nx);
					const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
					MrcsFastReader::decodeSlice<float>(raw_slice, npix, meta.mode, meta.swap, MULTIDIM_ARRAY(dst));
					dst.setXmippOrigin();
					return true;
				},
				/*advise_dontneed=*/true);

			if (!ok)
			{
				std::lock_guard<std::mutex> lk(fb_mtx);
				fallback_groups.push_back(gidx);
			}
		}
		}
		catch (...)
		{
			std::lock_guard<std::mutex> lk(fb_mtx);
			if (!worker_exc)
				worker_exc = std::current_exception();
			failed.store(true, std::memory_order_relaxed);
		}
	};

	if (n_threads <= 1)
	{
		worker_fn();
	}
	else
	{
		std::vector<std::thread> workers;
		workers.reserve((size_t)n_threads);
		for (int t = 0; t < n_threads; t++)
			workers.emplace_back(worker_fn);
		for (size_t t = 0; t < workers.size(); t++)
			workers[t].join();
	}

	if (worker_exc)
		std::rethrow_exception(worker_exc);

	for (size_t fi = 0; fi < fallback_groups.size(); fi++)
	{
		const PrereadStackGroup &grp = stack_groups[fallback_groups[fi]];
		for (size_t r = 0; r < grp.reqs.size(); r++)
			fallback_part_ids.push_back((long int)grp.reqs[r].dst_index);
	}

	if (!fallback_part_ids.empty())
	{
		fImageHandler hFile;
		FileName fn_open_stack = "";
		for (size_t k = 0; k < fallback_part_ids.size(); k++)
		{
			const long int part_id = fallback_part_ids[k];
			const FileName &img_name = particles[part_id].name;
			long int dump = 0;
			FileName fn_stack;
			img_name.decompose(dump, fn_stack);
			if (fn_stack != fn_open_stack)
			{
				hFile.openFile(fn_stack, WRITE_READONLY);
				fn_open_stack = fn_stack;
			}
			Image<float> img;
			img.readFromOpenFile(img_name, hFile, -1, false);
			img().setXmippOrigin();
			particles[part_id].img = std::move(img());
		}
	}
	(void)verb;
}


// Read from file
bool Experiment::read(FileName fn_exp, FileName fn_tomo, FileName fn_motion,
                      bool do_ignore_particle_name, bool do_ignore_group_name, bool do_preread_images,
                      bool need_tiltpsipriors_for_helical_refine, bool set_offset_priors_to_offsets, int verb,
                      int nr_preread_threads)
{

//#define DEBUG_READ
#ifdef DEBUG_READ
	std::cerr << "Entering Experiment::read" << std::endl;
	Timer timer;
	int tall = timer.setNew("ALL");
	int tread = timer.setNew("read");
	int tsort = timer.setNew("sort");
	int tfill = timer.setNew("fill");
	int tgroup = timer.setNew("find group");
	int tdef = timer.setNew("set defaults");
	int tend = timer.setNew("ending");
	char c;
	timer.tic(tall);
	timer.tic(tread);
#endif

    bool remove_priors_again = false;

	is_tomo = false;

    // Only open stacks once and then read multiple images
	fImageHandler hFile;
	long int dump;
	FileName fn_stack, fn_open_stack="";

	// Initialize by emptying everything
	clear();
	long int group_id = 0, part_id = 0;

	if (!fn_exp.isStarFile())
	{
		REPORT_ERROR("ERROR: Input particles should be provides in a STAR file.");
	}
	else
	{

        // MDimg and MDopt have to be read at the same time, so that the optics groups can be
		// renamed in case they are non-contiguous or not sorted
		ObservationModel::loadSafely(fn_exp, obsModel, MDimg, "particles", verb);
        is_tomo = obsModel.isTomoStack2D;

		// The below is useful for filenames on scratch disk (related to avoiding copying duplicate particles when doing symmetry expansion)
        nr_particles_per_optics_group.resize(obsModel.numberOfOpticsGroups(), 0);

        std::vector<std::vector<ParticleIndex>> particles_idx;
        if (is_tomo)
        {

            if (fn_tomo == "") REPORT_ERROR("ERROR: you need to provide --tomograms when refining 2D stacks of tilt series images");

            // For now read in particle table twice: once into MDimg and once into particleSet...
            // TODO: work with pointer to avoid duplication?
            // TODO: ObservationModel::loadSafely(fn_exp, obsModel, MDimg, "particles", verb, true, true);
            tomogramSet.read(fn_tomo, false);
            particleSet.read(fn_exp, fn_motion, false);

            // For checking tomogram sanity below
            particles_idx = particleSet.splitByTomogram(tomogramSet, false);

        }

		// Set is_3D from MDopt
		int mydim=2;
		obsModel.opticsMdt.getValue(EMDL_IMAGE_DIMENSIONALITY, mydim, 0);
		is_3D = (mydim == 3);

#ifdef DEBUG_READ
		std::cerr << "Done reading MDimg" << std::endl;
		timer.toc(tread);
		timer.tic(tsort);
		//std::cerr << "Press any key to continue..." << std::endl;
		//std::cin >> c;
#endif

		// Sort input particles on micrograph (or tomogram) name
		EMDLabel my_sort_column = (is_3D) ? EMDL_TOMO_NAME : EMDL_MICROGRAPH_NAME;
		if (MDimg.containsLabel(my_sort_column))  MDimg.newSort(my_sort_column);

#ifdef DEBUG_READ
		std::cerr << "Done sorting MDimg" << std::endl;
		std::cerr << " MDimg.numberOfObjects()= " << MDimg.numberOfObjects() << std::endl;
		timer.toc(tsort);
		timer.tic(tfill);
		long nr_read = 0;
#endif
		// allocate 1 block of memory
		particles.reserve(MDimg.numberOfObjects());

        Tomogram tomogram;
        FileName prev_tomo_name = "";
        std::unordered_map<std::string, long int> group_name_to_id;
        for (size_t i = 0; i < groups.size(); i++)
            group_name_to_id[groups[i].name] = groups[i].id;

		// Now Loop over all objects in the metadata file and fill the logical tree of the experiment
		for (long int part_id = 0; part_id < MDimg.numberOfObjects(); part_id++)
		{
			// Get the optics group of this particle
			int optics_group = obsModel.getOpticsGroup(MDimg, part_id);

#ifdef DEBUG_READ
			timer.tic(tgroup);
#endif

			// For example in particle_polishing the groups are not needed...
			if (!do_ignore_group_name)
			{
				FileName group_name="";
				// Check whether there is a group label, if not use a group for each micrograph
				if (MDimg.containsLabel(EMDL_MLMODEL_GROUP_NAME))
				{
					MDimg.getValue(EMDL_MLMODEL_GROUP_NAME, group_name, part_id);
				}
				else
				{
					FileName mic_name = getMicrographName(part_id);
                    FileName fn_pre, fn_jobnr;
					decomposePipelineFileName(mic_name, fn_pre, fn_jobnr, group_name);
				}

				// If this group did not exist yet, add it to the experiment (O(1) hash lookup)
				auto git = group_name_to_id.find(group_name);
				if (git != group_name_to_id.end())
				{
					group_id = git->second;
				}
				else
				{
					group_id = addGroup(group_name, optics_group);
					group_name_to_id[group_name] = group_id;
				}
			}
			else
			{
				// All images belong to the same micrograph and group
				if (part_id == 0) group_id = addGroup("group", 0);
                else group_id = 0;
			}

            // The group number is only set upon reading: it is not read from the STAR file itself,
            // there the only thing that matters is the order of the micrograph_names
            // Write igroup+1, to start numbering at one instead of at zero
            MDimg.setValue(EMDL_MLMODEL_GROUP_NO, group_id + 1, part_id);

#ifdef DEBUG_READ
				timer.toc(tgroup);
#endif

			// If there is an EMDL_PARTICLE_RANDOM_SUBSET entry in the input STAR-file, then set the random_subset, otherwise use default (0)
			int my_random_subset;
			if (!MDimg.getValue(EMDL_PARTICLE_RANDOM_SUBSET, my_random_subset, part_id))
			{
				my_random_subset = 0;
			}


            FileName img_name;
            MDimg.getValue(EMDL_IMAGE_NAME, img_name, part_id);

			// Now get all the images for this particle (only one for SPA, multiple for STA)
            if (is_tomo)
            {

                // Find the tomogram this particle belongs to
                std::string tomo_name = MDimg.getString(EMDL_TOMO_NAME, part_id);
                int tomo_id = tomogramSet.getTomogramIndex(tomo_name);

                if (tomo_name != prev_tomo_name)
                {
                    tomogram = tomogramSet.loadTomogram(tomo_id, false, false, false, -999, -999, -999, true);  // Ignore tomo size
                    prev_tomo_name = tomo_name;

                    // Tomogram sanity checks
                    tomogram.validateParticleOptics(particles_idx[tomo_id], particleSet);
                    particleSet.checkTrajectoryLengths(particles_idx[tomo_id], tomogram.frameCount, "exp_model.read");
                }

                // Add this particle to the Experiment, with its tomogram
                addParticle(img_name, optics_group, group_id, my_random_subset, tomo_id);

                // Pre-orientation of this particle in the tomogram
                ParticleIndex id(part_id);
                d3Matrix A = particleSet.getSubtomogramMatrix(id);
                const d3Vector pos = particleSet.getPosition(id, tomogram.centre, true);


                // Add only the visible images for this particle
                std::vector<int> isVisible = particleSet.getVisibleFrames(id);
                for (int f = 0; f < tomogram.frameCount; f++)
                {

                    if (isVisible[f] > 0)
                    {
                        float dose = tomogram.getCumulativeDose(f);

                        d4Matrix P = tomogram.projectionMatrices[f] * d4Matrix(A);

                        CTF ctf = tomogram.getCtf(f, pos);

                        addImageToParticle(part_id, &P, &ctf, dose, tomogram.BfactorPerElectronDose);
                    }
                }
            }
            else
            {
                // Add this particle to the Experiment
                addParticle(img_name, optics_group, group_id, my_random_subset);

                // Create a new image in this particle
                addImageToParticle(part_id);
            }
#ifdef DEBUG_READ
			nr_read++;
#endif
		} // end loop over all objects in MDimg (part_id)

		if (do_preread_images)
		{
			prereadImages(verb, nr_preread_threads);
		}

#ifdef DEBUG_READ
		timer.toc(tfill);
		timer.tic(tdef);
		std::cerr << " nr_read= " << nr_read << " particles.size()= " << particles.size() << " groups.size()= " << groups.size() << std::endl;
#endif

		// Check for the presence of multiple bodies (for multi-body refinement)
		bool is_done = false;
		nr_bodies = 0;
		while (!is_done)
		{
			std::string tablename = "images_body_" + integerToString(nr_bodies+1);
                        MetaDataTable MDimgin;
			if (MDimgin.read(fn_exp, tablename) > 0)
			{
				nr_bodies++;
				MDbodies.push_back(MDimgin);
			}
			else
			{
				is_done = true;
			}
		}
		// Even if we don't do multi-body refinement, then nr_bodies is still 1
		nr_bodies = XMIPP_MAX(nr_bodies, 1);
	}

#ifdef DEBUG_READ
	std::cerr << "Done filling MDimg" << std::endl;
	//std::cerr << "Press any key to continue..." << std::endl;
	//std::cin >> c;
#endif

	// Make sure some things are always set in the MDimg
	bool have_rot  = MDimg.containsLabel(EMDL_ORIENT_ROT);
	bool have_tilt = MDimg.containsLabel(EMDL_ORIENT_TILT);
	bool have_psi  = MDimg.containsLabel(EMDL_ORIENT_PSI);
	bool have_xoff = MDimg.containsLabel(EMDL_ORIENT_ORIGIN_X_ANGSTROM);
	bool have_yoff = MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Y_ANGSTROM);
	bool have_zoff = MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Z_ANGSTROM);
	bool have_zcoord = MDimg.containsLabel(EMDL_IMAGE_COORD_Z);
	bool have_clas = MDimg.containsLabel(EMDL_PARTICLE_CLASS);
	bool have_norm = MDimg.containsLabel(EMDL_IMAGE_NORM_CORRECTION);

	// Jan20,2016 - Helical reconstruction
	bool have_tilt_prior = MDimg.containsLabel(EMDL_ORIENT_TILT_PRIOR);
	bool have_psi_prior = MDimg.containsLabel(EMDL_ORIENT_PSI_PRIOR);
	bool have_tiltpsi = (have_tilt) && (have_psi);
	bool have_tiltpsi_prior = (have_tilt_prior) && (have_psi_prior);
	if (need_tiltpsipriors_for_helical_refine)
	{
		if (!have_tiltpsi_prior)
		{
			if (!have_tiltpsi)
				REPORT_ERROR("exp_model.cpp: Experiment::read(): Tilt and psi priors of helical segments are missing!");
		}
	}
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDimg)
	{
		RFLOAT dzero=0., done=1.;
		int izero = 0;
		if (!have_rot)
			MDimg.setValue(EMDL_ORIENT_ROT, dzero);
		if (!have_tilt)
			MDimg.setValue(EMDL_ORIENT_TILT, dzero);
		if (!have_psi)
			MDimg.setValue(EMDL_ORIENT_PSI, dzero);
		if (!have_xoff)
			MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, dzero);
		if (!have_yoff)
			MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, dzero);
		if ( (!have_zoff) && (have_zcoord) )
			MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, dzero);
		if (!have_clas)
			MDimg.setValue(EMDL_PARTICLE_CLASS, izero);
		if (!have_norm)
			MDimg.setValue(EMDL_IMAGE_NORM_CORRECTION, done);
		if (need_tiltpsipriors_for_helical_refine && have_tiltpsi_prior) // If doing 3D helical reconstruction and PRIORs exist
		{
			RFLOAT tilt = 0., psi = 0.;
			if (have_tiltpsi)
				MDimg.getValue(EMDL_ORIENT_TILT, tilt);
			// If ANGLEs do not exist or they are all set to 0 (from a Class2D job), copy values of PRIORs to ANGLEs
			if ( (!have_tiltpsi) || ((have_tiltpsi) && (ABS(tilt) < 0.001)) )
			{
				MDimg.getValue(EMDL_ORIENT_TILT_PRIOR, tilt);
				MDimg.getValue(EMDL_ORIENT_PSI_PRIOR, psi);
				MDimg.setValue(EMDL_ORIENT_TILT, tilt);
				MDimg.setValue(EMDL_ORIENT_PSI, psi);
			}
		}

        if (set_offset_priors_to_offsets)
        {
            RFLOAT off;
            if (!MDimg.containsLabel(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM))
            {
                MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, off);
                MDimg.setValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, off);
                remove_priors_again = true;
            }
            if (!MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM))
            {
                MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, off);
                MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, off);
            }
            if (have_zcoord && !MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM))
            {
                MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, off);
                MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM, off);
            }
        }
	}

    // Make sure the partTable in particleSet is kept the same as MDimg in Experiment, for reading from it in ml_optimiser.cpp
    // TODO! Make use of pointers to avoid duplication of entire MDimg here...
    if (is_tomo) particleSet.partTable = MDimg;

    // Keep track whether priors that were added above should be removed again later...
    return remove_priors_again;

#ifdef DEBUG_READ
	timer.toc(tdef);
	std::cerr << "Done setting defaults MDimg" << std::endl;
	timer.toc(tall);
	timer.printTimes(false);
	//std::cerr << "Writing out debug_data.star" << std::endl;
	//write("debug");
	//exit(0);
#endif
}

// Write to stream (shared by synchronous Experiment::write and async checkpoint serializer)
void Experiment::writeToStream(std::ostream &ofs, bool remove_offset_priors)
{
    if (is_tomo) obsModel.generalMdt.write(ofs);

    obsModel.opticsMdt.write(ofs);
    if (remove_offset_priors)
    {
        if (MDimg.containsLabel(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM))
            MDimg.deactivateLabel(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM);
        if (MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM))
            MDimg.deactivateLabel(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM);
        if (MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM))
            MDimg.deactivateLabel(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM);
    }
    MDimg.write(ofs);

    if (nr_bodies > 1)
    {
        for (int ibody = 0; ibody < nr_bodies; ibody++)
        {
            MDbodies[ibody].write(ofs);
        }
    }
}

// Write to file
void Experiment::write(FileName fn_out, bool remove_offset_priors)
{
    std::vector<char> io_buf(4ULL << 20);
    std::ofstream ofs;
    ofs.rdbuf()->pubsetbuf(io_buf.data(), (std::streamsize)io_buf.size());
    ofs.open(fn_out.c_str());
    writeToStream(ofs, remove_offset_priors);
}
