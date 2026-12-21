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

#include <cstdlib>
#include <src/ml_optimiser.h>
#include "src/acc/acc_ctf_cache_job.h"
#include "src/i49_writer.h"

/**************************************************************************
		Main
 **************************************************************************/
int main(int argc, char **argv)
{
	 MlOptimiser optimiser;

	try
	{
		// Read in parameters from the command line
		// I102: store multi-body body masks compactly (bit-exact; RELION_MULTIBODY_HOST_MEM=0 keeps the stock storage)
		MlModel::compact_body_masks = (MlModel::multibodyHostMemMode() >= 1);
		optimiser.read(argc, argv);

		// Set up things
		optimiser.initialise();

		// Do the real work
		acc_ctf_cache::Job cache(0);
		optimiser.iterate();
		cache.flush();
	}
	catch (RelionError XE)
	{
		try { i49w::flush(); } catch (...) {}
		//optimiser.usage();
		std::cerr << XE;

		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
