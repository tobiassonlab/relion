// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef BLUSH_DAEMON_H_
#define BLUSH_DAEMON_H_

#include <string>
#include <sys/types.h>
#include "src/multidim_array.h"
#include "src/complex.h"
#include "src/filename.h"

class BlushDaemonClient
{
public:
	static BlushDaemonClient& instance();

	// Start a persistent local Blush daemon owned by this process.
	// Returns false cleanly if disabled (RELION_BLUSH_NO_DAEMON=1) or startup fails.
	bool startLocal(const std::string &blush_args, int verb = 0);

	// Attach to an already-started daemon socket on the same host (used by MPI co-located ranks).
	bool attach(const std::string &sock_path);

	// Cleanly shut down the daemon if owned by this process, and detach.
	void shutdown();

	bool isActive() const { return active; }
	int numWorkers() const { return num_workers; }
	const std::string& socketPath() const { return sock_path; }

	// Run Blush via daemon using an existing STAR file on disk.
	bool runStarFile(const std::string &star_file, const std::string &blush_args, std::string &err_out);

	// Run Blush via daemon using an existing STAR file, routing the denoised 3D output
	// volume through /dev/shm when available and RELION_BLUSH_KEEP_FILES is not set.
	// Sets used_shm_out=true and populates vol_out directly on SHM output hit.
	bool runStarFileWithShmOut(
			const std::string &star_file,
			const std::string &blush_args,
			int ori_size,
			int ref_dim,
			MultidimArray<RFLOAT> &vol_out,
			bool &used_shm_out,
			std::string &err_out);

	// Run Blush via daemon using compact float32 Fourier arrays in /dev/shm (zero disk MRC I/O).
	// Returns false (with fatal_err=false) if preconditions are not met (e.g. /dev/shm space tight or
	// RELION_BLUSH_KEEP_FILES=1), allowing seamless fallback to runStarFile / standard disk path.
	// If daemon execution itself fails, sets fatal_err=true and populates err_out.
	bool runCompactShm(
			const MultidimArray<Complex> &data,
			const MultidimArray<RFLOAT> &weight,
			MultidimArray<RFLOAT> &vol_out,
			const FileName &fn_out,
			const MultidimArray<RFLOAT> &fsc_halves,
			const MultidimArray<RFLOAT> &tau2,
			int ori_size,
			int r_max,
			RFLOAT padding_factor,
			int ref_dim,
			RFLOAT pixel_size,
			RFLOAT particle_diameter,
			RFLOAT tau2_fudge,
			const std::string &blush_args,
			bool &fatal_err,
			std::string &err_out);

private:
	BlushDaemonClient();
	~BlushDaemonClient();
	BlushDaemonClient(const BlushDaemonClient&) = delete;
	BlushDaemonClient& operator=(const BlushDaemonClient&) = delete;

	bool sendRequest(const std::string &json_line, std::string &resp_line, std::string &err_out);
	bool ping();

	bool active;
	bool is_owner;
	pid_t child_pid;
	int num_workers;
	std::string sock_path;
};

#endif // BLUSH_DAEMON_H_
