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
#include "src/ctffind_runner.h"
#include <algorithm>
#include <atomic>
#include <exception>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <limits.h>
#include <locale>
#include <mutex>
#include <spawn.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <type_traits>
#include <unordered_set>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_mem_utils.h"
#elif _HIP_ENABLED
#include "src/acc/hip/hip_mem_utils.h"
#endif

extern char **environ;

static_assert(std::is_trivially_copyable<CtffindMicrographResult>::value,
              "CtffindMicrographResult must remain trivially copyable for MPI_Gatherv");

struct CtffindBatchWorker
{
	pid_t                    pid;
	int                      fd_in;
	int                      fd_out;
	int                      inner_threads;
	int                      pid_reg_slot;
	std::string              read_buf;

	CtffindBatchWorker() : pid(-1), fd_in(-1), fd_out(-1), inner_threads(1), pid_reg_slot(-1) {}
};

namespace {

constexpr uint64_t kShmSafetyMarginBytes   = 512ULL << 20; // 512 MiB headroom on /dev/shm
constexpr uint64_t kStageInitMinBytes      = 16ULL << 20;  // 16 MiB min for staged outputs
constexpr uint64_t kMaxInputStageFileBytes = 512ULL << 20; // Cap per-file /dev/shm input staging at 512 MiB
constexpr int      kMaxTrackedPids         = 256;
constexpr int      kMaxTrackedFileSlots    = 1024;
constexpr int      kFilesPerWorkerSlot     = 6;

// Async-signal-safe cleanup registry for SIGTERM/SIGINT
static char                  g_stage_dir[PATH_MAX] = {0};
static volatile sig_atomic_t g_stage_dir_active    = 0;
static volatile pid_t        g_child_pids[kMaxTrackedPids];
static char                  g_tracked_files[kMaxTrackedFileSlots][PATH_MAX];
static volatile sig_atomic_t g_tracked_file_active[kMaxTrackedFileSlots];
static volatile sig_atomic_t g_signal_handlers_installed = 0;

static std::mutex g_spawn_mutex;
static std::mutex g_registry_mutex;

static void ctffindSignalHandler(int sig)
{
	for (int i = 0; i < kMaxTrackedPids; i++)
	{
		pid_t p = g_child_pids[i];
		if (p > 0)
			kill(p, SIGTERM);
	}
	for (int i = 0; i < kMaxTrackedFileSlots; i++)
	{
		if (g_tracked_file_active[i] && g_tracked_files[i][0] != '\0')
			unlink(g_tracked_files[i]);
	}
	if (g_stage_dir_active && g_stage_dir[0] != '\0')
	{
		rmdir(g_stage_dir);
	}
	signal(sig, SIG_DFL);
	raise(sig);
}

static void installCtffindSignalHandlers()
{
	std::lock_guard<std::mutex> lk(g_registry_mutex);
	if (g_signal_handlers_installed)
		return;
	for (int i = 0; i < kMaxTrackedPids; i++)
		g_child_pids[i] = 0;
	for (int i = 0; i < kMaxTrackedFileSlots; i++)
	{
		g_tracked_file_active[i] = 0;
		g_tracked_files[i][0] = '\0';
	}
	signal(SIGPIPE, SIG_IGN);
	struct sigaction sa;
	std::memset(&sa, 0, sizeof(sa));
	sa.sa_handler = ctffindSignalHandler;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0;
	sigaction(SIGTERM, &sa, NULL);
	sigaction(SIGINT, &sa, NULL);
	g_signal_handlers_installed = 1;
}

static int registerChildPid(pid_t pid)
{
	if (pid <= 0) return -1;
	std::lock_guard<std::mutex> lk(g_registry_mutex);
	for (int i = 0; i < kMaxTrackedPids; i++)
	{
		if (g_child_pids[i] <= 0)
		{
			__atomic_store_n(&g_child_pids[i], pid, __ATOMIC_RELEASE);
			return i;
		}
	}
	return -1;
}

static void unregisterChildPid(int slot)
{
	if (slot < 0 || slot >= kMaxTrackedPids) return;
	__atomic_store_n(&g_child_pids[slot], (pid_t)0, __ATOMIC_RELEASE);
}

static void trackStageFile(int slot_idx, const std::string &path)
{
	if (slot_idx < 0 || slot_idx >= kMaxTrackedFileSlots) return;
	if (path.size() >= PATH_MAX) return;
	__atomic_store_n(&g_tracked_file_active[slot_idx], (sig_atomic_t)0, __ATOMIC_RELEASE);
	std::memcpy(g_tracked_files[slot_idx], path.c_str(), path.size() + 1);
	__atomic_store_n(&g_tracked_file_active[slot_idx], (sig_atomic_t)1, __ATOMIC_RELEASE);
}

static void untrackAndUnlinkStageFile(int slot_idx, const std::string &path)
{
	if (!path.empty())
		unlink(path.c_str());
	if (slot_idx >= 0 && slot_idx < kMaxTrackedFileSlots)
	{
		__atomic_store_n(&g_tracked_file_active[slot_idx], (sig_atomic_t)0, __ATOMIC_RELEASE);
		g_tracked_files[slot_idx][0] = '\0';
	}
}

static bool envFlagTrue(const char *name)
{
	const char *v = std::getenv(name);
	if (v == NULL) return false;
	return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
	        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
	        std::strcmp(v, "YES") == 0);
}

static bool parseBoolOption(const std::string &val, bool default_val)
{
	if (val.empty()) return default_val;
	std::string low;
	low.reserve(val.size());
	for (size_t i = 0; i < val.size(); i++)
		low.push_back((char)std::tolower((unsigned char)val[i]));
	if (low == "1" || low == "yes" || low == "y" || low == "true" || low == "on")
		return true;
	if (low == "0" || low == "no" || low == "n" || low == "false" || low == "off")
		return false;
	return default_val;
}

static bool hasShmSpace(const std::string &dir, uint64_t required_bytes)
{
	struct statvfs st;
	if (statvfs(dir.c_str(), &st) != 0)
		return false;
	const uint64_t avail = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
	return avail > required_bytes;
}

static bool isExecutableFile(const std::string &path)
{
	if (path.empty()) return false;
	struct stat st;
	if (stat(path.c_str(), &st) != 0) return false;
	if (!S_ISREG(st.st_mode)) return false;
	return (access(path.c_str(), X_OK) == 0);
}

static std::string findInPath(const std::string &name)
{
	if (name.find('/') != std::string::npos)
		return isExecutableFile(name) ? name : std::string();
	const char *path_env = std::getenv("PATH");
	if (path_env == NULL) return std::string();
	std::stringstream ss(path_env);
	std::string dir;
	while (std::getline(ss, dir, ':'))
	{
		if (dir.empty()) dir = ".";
		std::string cand = dir + "/" + name;
		if (isExecutableFile(cand))
			return cand;
	}
	return std::string();
}

static void replaceAllInPlace(std::string &text, const std::string &from, const std::string &to)
{
	if (from.empty() || from == to) return;
	size_t pos = 0;
	while ((pos = text.find(from, pos)) != std::string::npos)
	{
		text.replace(pos, from.size(), to);
		pos += to.size();
	}
}

static bool writeAllFd(int fd, const char *buf, size_t len)
{
	size_t off = 0;
	while (off < len)
	{
		ssize_t n = write(fd, buf + off, len - off);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			return false;
		}
		if (n == 0) return false;
		off += (size_t)n;
	}
	return true;
}

static std::string makeAtomicTempPath(const std::string &final_path, int worker_slot)
{
	static std::atomic<unsigned long long> g_tmp_seq(0);
	unsigned long long seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
	size_t slash = final_path.find_last_of('/');
	std::string dir = (slash == std::string::npos) ? "" : final_path.substr(0, slash + 1);
	std::string base = (slash == std::string::npos) ? final_path : final_path.substr(slash + 1);
	std::ostringstream oss;
	oss << dir << "." << base << ".tmp." << (unsigned long)getpid() << "." << worker_slot << "." << seq;
	return oss.str();
}

static bool writeStringAtomic(const std::string &final_path, const std::string &content, int worker_slot)
{
	std::string tmp_path = makeAtomicTempPath(final_path, worker_slot);
	int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
	if (fd < 0) return false;
	bool ok = writeAllFd(fd, content.data(), content.size());
	if (close(fd) != 0) ok = false;
	if (!ok || rename(tmp_path.c_str(), final_path.c_str()) != 0)
	{
		unlink(tmp_path.c_str());
		return false;
	}
	return true;
}

static bool copyFileBuffered(const std::string &src_path, const std::string &dst_path)
{
	int fd_in = open(src_path.c_str(), O_RDONLY);
	if (fd_in < 0) return false;
	int fd_out = open(dst_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
	if (fd_out < 0)
	{
		close(fd_in);
		return false;
	}
	constexpr size_t kBufSize = 4ULL << 20; // 4 MiB sequential I/O buffer
	std::vector<char> buf(kBufSize);
	bool ok = true;
	while (true)
	{
		ssize_t n = read(fd_in, buf.data(), buf.size());
		if (n < 0)
		{
			if (errno == EINTR) continue;
			ok = false;
			break;
		}
		if (n == 0) break;
		if (!writeAllFd(fd_out, buf.data(), (size_t)n))
		{
			ok = false;
			break;
		}
	}
	close(fd_in);
	if (close(fd_out) != 0) ok = false;
	if (!ok) unlink(dst_path.c_str());
	return ok;
}

static bool copyFileAtomic(const std::string &src_path, const std::string &final_path, int worker_slot)
{
	std::string tmp_path = makeAtomicTempPath(final_path, worker_slot);
	int fd_in = open(src_path.c_str(), O_RDONLY);
	if (fd_in < 0) return false;
	int fd_out = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
	if (fd_out < 0)
	{
		close(fd_in);
		return false;
	}
	constexpr size_t kBufSize = 1ULL << 20; // 1 MiB buffer
	std::vector<char> buf(kBufSize);
	bool ok = true;
	while (true)
	{
		ssize_t n = read(fd_in, buf.data(), buf.size());
		if (n < 0)
		{
			if (errno == EINTR) continue;
			ok = false;
			break;
		}
		if (n == 0) break;
		if (!writeAllFd(fd_out, buf.data(), (size_t)n))
		{
			ok = false;
			break;
		}
	}
	close(fd_in);
	if (close(fd_out) != 0) ok = false;
	if (!ok || rename(tmp_path.c_str(), final_path.c_str()) != 0)
	{
		unlink(tmp_path.c_str());
		return false;
	}
	return true;
}

static bool copyTextFileRewrittenAtomic(const std::string &src_path,
                                        const std::string &final_path,
                                        const std::string &from1, const std::string &to1,
                                        const std::string &from2, const std::string &to2,
                                        int worker_slot)
{
	std::ifstream in(src_path.c_str(), std::ios::in | std::ios::binary);
	if (!in) return false;
	std::ostringstream ss;
	ss << in.rdbuf();
	in.close();
	std::string content = ss.str();
	replaceAllInPlace(content, from1, to1);
	replaceAllInPlace(content, from2, to2);
	return writeStringAtomic(final_path, content, worker_slot);
}

// Build an explicit copied envp with LC_ALL=C and OMP_NUM_THREADS=<inner_threads>
// without mutating global environ (thread-safe for posix_spawnp).
static void buildChildEnv(int inner_threads,
                          std::vector<std::string> &env_storage,
                          std::vector<char*> &envp_out)
{
	env_storage.clear();
	envp_out.clear();
	bool saw_lc_all = false;
	bool saw_omp    = false;
	const std::string omp_val = "OMP_NUM_THREADS=" + std::to_string(std::max(1, inner_threads));

	if (environ != NULL)
	{
		for (char **e = environ; *e != NULL; e++)
		{
			std::string entry(*e);
			if (entry.compare(0, 7, "LC_ALL=") == 0)
			{
				env_storage.push_back("LC_ALL=C");
				saw_lc_all = true;
			}
			else if (entry.compare(0, 16, "OMP_NUM_THREADS=") == 0)
			{
				env_storage.push_back(omp_val);
				saw_omp = true;
			}
			else
			{
				env_storage.push_back(entry);
			}
		}
	}
	if (!saw_lc_all) env_storage.push_back("LC_ALL=C");
	if (!saw_omp)    env_storage.push_back(omp_val);

	envp_out.reserve(env_storage.size() + 1);
	for (size_t i = 0; i < env_storage.size(); i++)
		envp_out.push_back(const_cast<char*>(env_storage[i].c_str()));
	envp_out.push_back(NULL);
}

static bool spawnWithPipes(const std::vector<std::string> &argv_str,
                           int inner_threads,
                           bool stdin_devnull,
                           pid_t &pid_out,
                           int &fd_in_out,
                           int &fd_out_out)
{
	pid_out = -1;
	fd_in_out = -1;
	fd_out_out = -1;
	if (argv_str.empty()) return false;

	std::lock_guard<std::mutex> lk(g_spawn_mutex);

	int in_pipe[2]  = {-1, -1};
	int out_pipe[2] = {-1, -1};

	if (!stdin_devnull)
	{
		if (pipe2(in_pipe, O_CLOEXEC) != 0)
			return false;
	}
	if (pipe2(out_pipe, O_CLOEXEC) != 0)
	{
		if (!stdin_devnull) { close(in_pipe[0]); close(in_pipe[1]); }
		return false;
	}

	posix_spawn_file_actions_t actions;
	if (posix_spawn_file_actions_init(&actions) != 0)
	{
		if (!stdin_devnull) { close(in_pipe[0]); close(in_pipe[1]); }
		close(out_pipe[0]); close(out_pipe[1]);
		return false;
	}

	if (stdin_devnull)
		posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
	else
		posix_spawn_file_actions_adddup2(&actions, in_pipe[0], STDIN_FILENO);

	posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
	posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDERR_FILENO);

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
	posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#elif defined(__linux__)
	if (DIR *dp = opendir("/proc/self/fd"))
	{
		int dir_fd = dirfd(dp);
		struct dirent *de;
		while ((de = readdir(dp)) != NULL)
		{
			char *endp = NULL;
			long fd = std::strtol(de->d_name, &endp, 10);
			if (endp != de->d_name && *endp == '\0' && fd >= 3 && fd != dir_fd)
				posix_spawn_file_actions_addclose(&actions, (int)fd);
		}
		closedir(dp);
	}
#endif

	std::vector<char*> argv_c;
	argv_c.reserve(argv_str.size() + 1);
	for (size_t i = 0; i < argv_str.size(); i++)
		argv_c.push_back(const_cast<char*>(argv_str[i].c_str()));
	argv_c.push_back(NULL);

	std::vector<std::string> env_storage;
	std::vector<char*> envp_c;
	buildChildEnv(inner_threads, env_storage, envp_c);

	pid_t child = -1;
	int rc = posix_spawnp(&child, argv_str[0].c_str(), &actions, NULL, argv_c.data(), envp_c.data());
	posix_spawn_file_actions_destroy(&actions);

	if (!stdin_devnull) close(in_pipe[0]);
	close(out_pipe[1]);

	if (rc != 0 || child <= 0)
	{
		if (!stdin_devnull) close(in_pipe[1]);
		close(out_pipe[0]);
		return false;
	}

	pid_out = child;
	fd_in_out = stdin_devnull ? -1 : in_pipe[1];
	fd_out_out = out_pipe[0];
	return true;
}

static bool runOneShotProcess(const std::vector<std::string> &argv_str,
                              int inner_threads,
                              const std::string &stdin_data,
                              bool stdin_devnull,
                              std::string &stdout_out,
                              int &exit_status_out)
{
	stdout_out.clear();
	exit_status_out = -1;

	pid_t pid = -1;
	int fd_in = -1, fd_out = -1;
	if (!spawnWithPipes(argv_str, inner_threads, stdin_devnull, pid, fd_in, fd_out))
		return false;

	int reg_slot = registerChildPid(pid);

	if (!stdin_devnull && fd_in >= 0)
	{
		if (!stdin_data.empty())
			writeAllFd(fd_in, stdin_data.data(), stdin_data.size());
		close(fd_in);
		fd_in = -1;
	}

	char buf[8192];
	while (true)
	{
		ssize_t n = read(fd_out, buf, sizeof(buf));
		if (n < 0)
		{
			if (errno == EINTR) continue;
			break;
		}
		if (n == 0) break;
		stdout_out.append(buf, (size_t)n);
	}
	close(fd_out);

	int status = 0;
	while (waitpid(pid, &status, 0) < 0)
	{
		if (errno != EINTR) break;
	}
	unregisterChildPid(reg_slot);

	if (WIFEXITED(status))
		exit_status_out = WEXITSTATUS(status);
	else
		exit_status_out = 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 1);
	return true;
}

static bool runPersistentBatchJob(CtffindBatchWorker *worker,
                                  const std::string &prompt_data,
                                  std::string &captured_log,
                                  int &job_status,
                                  bool &worker_died)
{
	captured_log.clear();
	job_status = 1;
	worker_died = false;
	if (worker == NULL || worker->pid <= 0 || worker->fd_in < 0 || worker->fd_out < 0)
	{
		worker_died = true;
		return false;
	}

	if (!writeAllFd(worker->fd_in, prompt_data.data(), prompt_data.size()))
	{
		worker_died = true;
		return false;
	}

	const std::string kSentinelPrefix = "<<<CTFFIND_BATCH_END status=";
	char buf[8192];
	while (true)
	{
		size_t pos = worker->read_buf.find(kSentinelPrefix);
		if (pos != std::string::npos)
		{
			size_t nl = worker->read_buf.find('\n', pos);
			if (nl != std::string::npos)
			{
				captured_log = worker->read_buf.substr(0, pos);
				std::string sentinel_line = worker->read_buf.substr(pos, nl - pos);
				worker->read_buf.erase(0, nl + 1);

				int parsed_status = 1;
				if (std::sscanf(sentinel_line.c_str(), "<<<CTFFIND_BATCH_END status=%d>>>", &parsed_status) == 1)
					job_status = parsed_status;
				else
					job_status = 1;

				// If the worker exited after a fatal mid-prompt error, notice it so caller respawns cleanly
				if (job_status != 0)
				{
					int st = 0;
					pid_t r = waitpid(worker->pid, &st, WNOHANG);
					if (r == worker->pid)
					{
						unregisterChildPid(worker->pid_reg_slot);
						worker->pid_reg_slot = -1;
						worker->pid = -1;
						worker_died = true;
					}
				}
				return true;
			}
		}

		ssize_t n = read(worker->fd_out, buf, sizeof(buf));
		if (n < 0)
		{
			if (errno == EINTR) continue;
			worker_died = true;
			return false;
		}
		if (n == 0)
		{
			// EOF before sentinel: worker crashed or exited prematurely
			captured_log = worker->read_buf;
			worker->read_buf.clear();
			worker_died = true;
			return false;
		}
		worker->read_buf.append(buf, (size_t)n);
	}
}

struct SemGuard
{
	sem_t *sem;
	bool   locked;
	explicit SemGuard(sem_t *s) : sem(s), locked(false)
	{
		if (sem != NULL)
		{
			while (sem_wait(sem) != 0)
			{
				if (errno != EINTR) break;
			}
			locked = true;
		}
	}
	void unlock()
	{
		if (locked && sem != NULL)
		{
			sem_post(sem);
			locked = false;
		}
	}
	~SemGuard()
	{
		unlock();
	}
};

static void initEmptyResult(CtffindMicrographResult &r, long int orig_idx)
{
	std::memset(&r, 0, sizeof(r));
	r.orig_index    = orig_idx;
	r.valid         = 0;
	r.has_tilt      = 0;
	r.has_thickness = 0;
	r.maxres        = -999.;
	r.valscore      = -999.;
	r.phaseshift    = -999.;
}

static bool parseVersionBanner(const std::string &banner, int &maj, int &minv, int &pat)
{
	maj = minv = pat = 0;
	std::istringstream iss(banner);
	std::string line;
	while (std::getline(iss, line))
	{
		size_t pos = line.find("Version");
		if (pos == std::string::npos) continue;
		// Skip "Library Version :" line from cisTEM banner
		if (pos >= 8 && line.substr(pos - 8, 8) == "Library ") continue;
		size_t colon = line.find(':', pos);
		if (colon == std::string::npos) continue;
		std::string ver = line.substr(colon + 1);
		size_t first = ver.find_first_not_of(" \t\r\n");
		if (first == std::string::npos) continue;
		ver = ver.substr(first);
		int a = 0, b = 0, c = 0;
		int n = std::sscanf(ver.c_str(), "%d.%d.%d", &a, &b, &c);
		if (n >= 2)
		{
			maj = a;
			minv = b;
			pat = (n >= 3) ? c : 0;
			return true;
		}
	}
	return false;
}

} // anonymous namespace

CtffindRunner::CtffindRunner()
	: verb(1),
	  do_use_without_doseweighting(false),
	  is_tomo(false),
	  localsearch_nominal_defocus_range(10000.),
	  bfactor_dose(100.),
	  ctf_win(-1),
	  is_ctffind4(false),
	  is_ctffind5(false),
	  ctffind_ver_major(0),
	  ctffind_ver_minor(0),
	  ctffind_ver_patch(0),
	  supports_batch_stdin(false),
	  nr_threads(1),
	  use_given_ps(false),
	  do_extra_ice(false),
	  do_movie_thon_rings(false),
	  avg_movie_frames(1),
	  do_phaseshift(false),
	  phase_min(0.),
	  phase_max(180.),
	  phase_step(10.),
	  continue_old(false),
	  do_at_most(-1),
	  box_size(512.),
	  resol_min(100.),
	  resol_max(7.),
	  min_defocus(10000.),
	  max_defocus(50000.),
	  step_defocus(250.),
	  amount_astigmatism(0.),
	  Voltage(-1.),
	  Cs(-1.),
	  AmplitudeConstrast(-1.),
	  Magnification(10000.),
	  angpix(-1.),
	  ice_min(0.25),
	  ice_max(0.28),
	  do_only_join_results(false),
	  xdim(0),
	  ydim(0),
	  do_fast_search(false),
	  do_tilt_search(false),
	  do_thickness(false),
	  thickness_1d(true),
	  thickness_2d(true),
	  thickness_res_min(30.),
	  thickness_res_max(3.),
	  thickness_rounded_square(false),
	  thickness_downweight(false),
	  devCount(0),
	  stage_on_shm(false)
{}

CtffindRunner::~CtffindRunner()
{
	cleanupStageDir();
}

int CtffindRunner::getCtffindIoThreads()
{
	const char *env = std::getenv("RELION_CTFFIND_IO_THREADS");
	if (env != NULL && env[0] != '\0')
	{
		int v = std::atoi(env);
		if (v >= 1 && v <= 64) return v;
	}
	return 4;
}

void CtffindRunner::initStageDir()
{
	if (!stage_dir.empty()) return;
	installCtffindSignalHandlers();

	std::string base = "/dev/shm";
	stage_on_shm = false;
	if (!envFlagTrue("RELION_CTFFIND_NO_SHM") &&
	    access(base.c_str(), W_OK | X_OK) == 0 &&
	    hasShmSpace(base, kStageInitMinBytes + kShmSafetyMarginBytes))
	{
		stage_on_shm = true;
	}
	else
	{
		base = "/tmp";
		stage_on_shm = false;
	}

	std::ostringstream oss;
	oss << base << "/rctffind_" << (unsigned long)getuid() << "_" << (unsigned long)getpid();
	std::string candidate = oss.str();
	if (mkdir(candidate.c_str(), 0700) != 0 && errno != EEXIST)
	{
		if (stage_on_shm)
		{
			stage_on_shm = false;
			oss.str("");
			oss << "/tmp/rctffind_" << (unsigned long)getuid() << "_" << (unsigned long)getpid();
			candidate = oss.str();
			mkdir(candidate.c_str(), 0700);
		}
	}
	stage_dir = candidate;

	if (stage_dir.size() < PATH_MAX)
	{
		std::lock_guard<std::mutex> lk(g_registry_mutex);
		std::memcpy(g_stage_dir, stage_dir.c_str(), stage_dir.size() + 1);
		__atomic_store_n(&g_stage_dir_active, (sig_atomic_t)1, __ATOMIC_RELEASE);
	}
}

void CtffindRunner::cleanupStageDir()
{
	if (stage_dir.empty()) return;
	if (DIR *dp = opendir(stage_dir.c_str()))
	{
		struct dirent *de;
		while ((de = readdir(dp)) != NULL)
		{
			if (std::strcmp(de->d_name, ".") == 0 || std::strcmp(de->d_name, "..") == 0)
				continue;
			std::string child = stage_dir + "/" + de->d_name;
			unlink(child.c_str());
		}
		closedir(dp);
	}
	rmdir(stage_dir.c_str());
	{
		std::lock_guard<std::mutex> lk(g_registry_mutex);
		__atomic_store_n(&g_stage_dir_active, (sig_atomic_t)0, __ATOMIC_RELEASE);
		g_stage_dir[0] = '\0';
		for (int i = 0; i < kMaxTrackedFileSlots; i++)
		{
			__atomic_store_n(&g_tracked_file_active[i], (sig_atomic_t)0, __ATOMIC_RELEASE);
			g_tracked_files[i][0] = '\0';
		}
	}
	stage_dir.clear();
	stage_on_shm = false;
}

void CtffindRunner::read(int argc, char **argv, int rank)
{
	parser.setCommandLine(argc, argv);
	int gen_section = parser.addSection("General options");
	int ctf_section = parser.addSection("CTF estimation");
	fn_in = parser.getOption("--i", "STAR file with all input micrographs, or a unix wildcard to all micrograph files, e.g. \"mics/*.mrc\"");
	do_use_without_doseweighting = parser.checkOption("--use_noDW", "Estimate CTFs from rlnMicrographNameNoDW instead of rlnMicrographName (only after MotionCor2)");
	fn_out = parser.getOption("--o", "Directory, where all output files will be stored", "CtfEstimate/");
	do_only_join_results = parser.checkOption("--only_make_star", "Don't estimate any CTFs, only join all logfile results in a STAR file");
	continue_old = parser.checkOption("--only_do_unfinished", "Only estimate CTFs for those micrographs for which there is not yet a logfile with Final values.");
	do_at_most = textToInteger(parser.getOption("--do_at_most", "Only process up to this number of (unprocessed) micrographs.", "-1"));
	// Use a smaller squared part of the micrograph to estimate CTF (e.g. to avoid film labels...)
	ctf_win = textToInteger(parser.getOption("--ctfWin", "Size (in pixels) of a centered, squared window to use for CTF-estimation", "-1"));

	int tomo_section = parser.addSection("Tomography-specific parameters");
	localsearch_nominal_defocus_range = textToFloat(parser.getOption("--localsearch_nominal_defocus", "If positive, search defoci (+/-) around rlnTomoNominalDefocus (in A)", "10000."));
	bfactor_dose = textToFloat(parser.getOption("--exp_factor_dose", "If positive, use exponential factor by which to limit maxres per unit dose (maxres*=exp(dose/factor))", "100."));

	int mic_section = parser.addSection("Microscopy parameters");
	// First parameter line in CTFFIND
	Cs = textToFloat(parser.getOption("--CS", "Spherical Aberration (mm) ", "-1"));
	Voltage = textToFloat(parser.getOption("--HT", "Voltage (kV)", "-1"));
	AmplitudeConstrast = textToFloat(parser.getOption("--AmpCnst", "Amplitude constrast", "-1"));
	angpix = textToFloat(parser.getOption("--angpix", "Pixel size in the input micrographs (A)", "-1"));

	int ctffind_section = parser.addSection("CTFFIND parameters");

	// Second parameter line in CTFFIND
	fn_ctffind_exe = parser.getOption("--ctffind_exe", "Location of ctffind executable (or through RELION_CTFFIND_EXECUTABLE environment variable)", "");
	box_size = textToFloat(parser.getOption("--Box", "Size of the boxes to calculate FFTs", "512"));
	resol_min = textToFloat(parser.getOption("--ResMin", "Minimum resolution (in A) to include in calculations", "100"));
	resol_max = textToFloat(parser.getOption("--ResMax", "Maximum resolution (in A) to include in calculations", "7"));
	min_defocus = textToFloat(parser.getOption("--dFMin", "Minimum defocus value (in A) to search", "10000"));
	max_defocus = textToFloat(parser.getOption("--dFMax", "Maximum defocus value (in A) to search", "50000"));
	step_defocus = textToFloat(parser.getOption("--FStep", "defocus step size (in A) for search", "250"));
	amount_astigmatism = textToFloat(parser.getOption("--dAst", "amount of astigmatism (in A)", "0"));

	int ctffind4_section = parser.addSection("CTFFIND4 / CTFFIND5 parameters");
	is_ctffind4 = parser.checkOption("--is_ctffind4", "The provided CTFFIND executable is CTFFIND4 (version 4.1+)");
	is_ctffind5 = parser.checkOption("--is_ctffind5", "The provided CTFFIND executable is CTFFIND5 (version 5.0+, overrides version probe if needed)");
	if (is_ctffind5)
		is_ctffind4 = true;
	use_given_ps = parser.checkOption("--use_given_ps", "Use pre-calculated power spectra?");
	ice_min = textToFloat(parser.getOption("--ice_min", "Minimum frequency for ice ring density (in 1/A)", "0.25"));
	ice_max = textToFloat(parser.getOption("--ice_max", "Maximum frequency for ice ring density (in 1/A)", "0.28"));
	do_extra_ice = parser.checkOption("--extra_ice_stats", "When using pre-calculated power spectra, one can calculate extra ice statistics, which may be useful for selection of icy data sets");
	do_movie_thon_rings = parser.checkOption("--do_movie_thon_rings", "Calculate Thon rings from movies?");
	avg_movie_frames = textToInteger(parser.getOption("--avg_movie_frames", "Average over how many movie frames (try to get 4 e-/A2)", "1"));
	movie_rootname = parser.getOption("--movie_rootname", "Rootname plus extension for movies", "_movie.mrcs");
	do_phaseshift = parser.checkOption("--do_phaseshift", "Estimate the phase shift in the images (e.g. from a phase-plate)");
	phase_min  = textToFloat(parser.getOption("--phase_min", "Minimum phase shift (in degrees)", "0."));
	phase_max  = textToFloat(parser.getOption("--phase_max", "Maximum phase shift (in degrees)", "180."));
	phase_step = textToFloat(parser.getOption("--phase_step", "Step in phase shift (in degrees)", "10."));
	nr_threads = textToInteger(parser.getOption("--j", "Number of parallel workers/threads (for CTFFIND 4.1+/5.0+)", "1"));
	do_fast_search = parser.checkOption("--fast_search", "Disable \"Slower, more exhaustive search\" in CTFFIND4.1/5.0 (faster but less accurate)");
	do_tilt_search = parser.checkOption("--tilt_search", "Run CTFFIND-4.1.15+/5.0+ sample tilt search algorithm");

	// CTFFIND 5.0+ sample ice thickness options
	do_thickness = parser.checkOption("--do_thickness", "Estimate sample ice thickness using CTFFIND 5.0+ Thon-ring node fitting");
	thickness_1d = parseBoolOption(parser.getOption("--thickness_1d", "CTFFIND5 thickness: use 1D brute-force search (1/yes or 0/no)", "1"), true);
	thickness_2d = parseBoolOption(parser.getOption("--thickness_2d", "CTFFIND5 thickness: use 2D refinement (1/yes or 0/no)", "1"), true);
	thickness_res_min = textToFloat(parser.getOption("--thickness_res_min", "CTFFIND5 thickness: low resolution limit (in A) for node fitting", "30."));
	thickness_res_max = textToFloat(parser.getOption("--thickness_res_max", "CTFFIND5 thickness: high resolution limit (in A) for node fitting", "3."));
	thickness_rounded_square = parser.checkOption("--thickness_rounded_square", "CTFFIND5 thickness: use rounded square wave modulation instead of sinc");
	thickness_downweight = parser.checkOption("--thickness_downweight", "CTFFIND5 thickness: downweight nodes during 2D refinement");

	// Initialise verb for non-parallel execution
	verb = 1;

	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
}

void CtffindRunner::usage()
{
	parser.writeUsage(std::cout);
}

void CtffindRunner::resolveCtffindExecutable()
{
	if (fn_ctffind_exe == "")
	{
		const char *penv = std::getenv("RELION_CTFFIND_EXECUTABLE");
		if (penv != NULL)
			fn_ctffind_exe = std::string(penv);
	}

	// If explicit executable is already valid (path or on PATH), keep it untouched!
	if (!fn_ctffind_exe.empty())
	{
		if (isExecutableFile(fn_ctffind_exe) || !findInPath(fn_ctffind_exe).empty())
			return;
	}

	// Auto-discover sibling ctffind5_neon / ctffind5 when default exe is empty or absent
	std::vector<std::string> candidates;
#ifdef __linux__
	char self_exe[PATH_MAX];
	ssize_t n = readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1);
	if (n > 0)
	{
		self_exe[n] = '\0';
		std::string exe_str(self_exe);
		size_t slash = exe_str.find_last_of('/');
		if (slash != std::string::npos)
		{
			std::string bin_dir = exe_str.substr(0, slash);
			candidates.push_back(bin_dir + "/ctffind5_neon");
			candidates.push_back(bin_dir + "/ctffind5");
			candidates.push_back(bin_dir + "/../ctffind5-neon/bin/ctffind5_neon");
			candidates.push_back(bin_dir + "/../../ctffind5-neon/bin/ctffind5_neon");
			candidates.push_back(bin_dir + "/../../../ctffind5-neon/bin/ctffind5_neon");
		}
	}
#endif
	for (size_t i = 0; i < candidates.size(); i++)
	{
		if (isExecutableFile(candidates[i]))
		{
			fn_ctffind_exe = candidates[i];
			return;
		}
	}

	std::string on_path = findInPath("ctffind5_neon");
	if (on_path.empty()) on_path = findInPath("ctffind5");
	if (!on_path.empty())
		fn_ctffind_exe = on_path;
}

void CtffindRunner::probeCtffindExecutable()
{
	ctffind_ver_major = 0;
	ctffind_ver_minor = 0;
	ctffind_ver_patch = 0;
	supports_batch_stdin = false;

	if (do_only_join_results)
	{
		if (is_ctffind5)
		{
			ctffind_ver_major = 5;
			is_ctffind4 = true;
		}
		return;
	}

	if (!fn_ctffind_exe.empty())
	{
		std::vector<std::string> probe_argv;
		probe_argv.push_back(fn_ctffind_exe);
		std::string banner;
		int rc = -1;
		if (runOneShotProcess(probe_argv, 1, "", true, banner, rc))
		{
			if (parseVersionBanner(banner, ctffind_ver_major, ctffind_ver_minor, ctffind_ver_patch))
			{
				if (ctffind_ver_major >= 4)
					is_ctffind4 = true;
				if (ctffind_ver_major >= 5)
					is_ctffind5 = true;
			}
		}
	}

	if (is_ctffind5 && ctffind_ver_major < 5)
	{
		ctffind_ver_major = 5;
		ctffind_ver_minor = 0;
		ctffind_ver_patch = 0;
		is_ctffind4 = true;
	}

	// Probe --batch-stdin capability once (for CTFFIND 5.0+ Neon workers)
	if (is_ctffind4 && ctffind_ver_major >= 5 && !fn_ctffind_exe.empty() && !envFlagTrue("RELION_CTFFIND_NO_BATCH"))
	{
		std::vector<std::string> help_argv;
		help_argv.push_back(fn_ctffind_exe);
		help_argv.push_back("--help");
		std::string help_out;
		int rc = -1;
		if (runOneShotProcess(help_argv, 1, "", true, help_out, rc))
		{
			if (help_out.find("--batch-stdin") != std::string::npos)
				supports_batch_stdin = true;
		}
	}
}

bool CtffindRunner::ctffindHasTiltPrompt() const
{
	if (do_phaseshift) return false;
	if (ctffind_ver_major > 4) return true;
	if (ctffind_ver_major == 4)
	{
		if (ctffind_ver_minor > 1) return true;
		if (ctffind_ver_minor == 1 && ctffind_ver_patch >= 15) return true;
	}
	// If version probe failed (0.0.0) but user explicitly requested --tilt_search, honour it
	if (ctffind_ver_major == 0 && do_tilt_search) return true;
	return false;
}

bool CtffindRunner::ctffindHasThicknessPrompt() const
{
	return (is_ctffind5 || ctffind_ver_major >= 5);
}

void CtffindRunner::validateCtffindOptions()
{
	if (use_given_ps && do_movie_thon_rings)
		REPORT_ERROR("ERROR: You cannot enable --use_given_ps and --do_movie_thon_rings simultaneously");

	if (use_given_ps && ctf_win != -1)
		REPORT_ERROR("ERROR* You cannot enable --use_given_ps and --ctfWin simultaneously.");

	if (use_given_ps)
		do_use_without_doseweighting = false;

	if (do_extra_ice && !use_given_ps)
		REPORT_ERROR("ERROR: You cannot use --extra_ice_stats without also using --use_given_ps");

	if (is_ctffind4 && ctf_win > 0 && do_movie_thon_rings)
		REPORT_ERROR("CtffindRunner::initialise ERROR: You cannot use a --ctfWin operation on movies.");

	if (do_tilt_search)
	{
		if (!is_ctffind4)
			REPORT_ERROR("ERROR: --tilt_search requires CTFFIND 4.1.15+ or 5.0+.");
		if (ctffind_ver_major > 0 && !ctffindHasTiltPrompt() && !do_phaseshift)
		{
			std::ostringstream oss;
			oss << "ERROR: --tilt_search requires CTFFIND 4.1.15+ or 5.0+ (detected version "
			    << ctffind_ver_major << "." << ctffind_ver_minor << "." << ctffind_ver_patch << ").";
			REPORT_ERROR(oss.str());
		}
		if (do_phaseshift)
			REPORT_ERROR("ERROR: --tilt_search and --do_phaseshift cannot be used simultaneously in CTFFIND.");
		if (use_given_ps)
			REPORT_ERROR("ERROR: --tilt_search cannot be used with --use_given_ps (amplitude spectrum input).");
	}

	if (do_thickness)
	{
		if (!ctffindHasThicknessPrompt())
		{
			std::ostringstream oss;
			oss << "ERROR: --do_thickness requires CTFFIND 5.0+ (detected version "
			    << ctffind_ver_major << "." << ctffind_ver_minor << "." << ctffind_ver_patch
			    << "; pass --is_ctffind5 to override if using a wrapper).";
			REPORT_ERROR(oss.str());
		}
		if (use_given_ps)
			REPORT_ERROR("ERROR: --do_thickness cannot be used with --use_given_ps (amplitude spectrum input).");
		if (thickness_res_max <= 0. || thickness_res_min <= thickness_res_max)
			REPORT_ERROR("ERROR: --thickness_res_min must be strictly greater than --thickness_res_max (> 0).");
	}
}

void CtffindRunner::loadInputMicrographs(std::vector<FileName> &fn_mic_given_all,
                                         std::vector<FileName> &fn_mic_ctf_given_all,
                                         std::vector<int> &optics_group_given_all,
                                         std::vector<RFLOAT> &pre_exp_given_all,
                                         std::vector<RFLOAT> &nom_def_given_all)
{
	fn_mic_given_all.clear();
	fn_mic_ctf_given_all.clear();
	optics_group_given_all.clear();
	pre_exp_given_all.clear();
	nom_def_given_all.clear();

	is_tomo = false;
	if (fn_in.isStarFile())
	{
		MetaDataTable MDin;

		// Check if this is a TomographyExperiment starfile, and if so, unpack into one large metadatatable
		if (tomogramSet.read(fn_in, 1))
		{
			is_tomo = true;
			tomogramSet.generateSingleMetaDataTable(MDin, obsModel);
		}
		else
		{
			ObservationModel::loadSafely(fn_in, obsModel, MDin, "micrographs", verb);
		}
		if (MDin.numberOfObjects() == 0)
		{
			REPORT_ERROR("ERROR: no input micrographs to work on.");
		}

		if (MDin.numberOfObjects() > 0 && !MDin.containsLabel(EMDL_MICROGRAPH_NAME))
			REPORT_ERROR("ERROR: There is no rlnMicrographName label in the input micrograph STAR file.");

		if (do_use_without_doseweighting && MDin.numberOfObjects() > 0 && !MDin.containsLabel(EMDL_MICROGRAPH_NAME_WODOSE))
			REPORT_ERROR("ERROR: You are using --use_noDW, but there is no rlnMicrographNameNoDW label in the input micrograph STAR file.");

		if (use_given_ps && MDin.numberOfObjects() > 0 && !MDin.containsLabel(EMDL_CTF_POWER_SPECTRUM))
			REPORT_ERROR("ERROR: You are using --use_given_ps, but there is no rlnCtfPowerSpectrum label in the input micrograph STAR file.");

		if (is_tomo && (localsearch_nominal_defocus_range > 0.) && !MDin.containsLabel(EMDL_TOMO_NOMINAL_DEFOCUS))
		{
			if (verb > 0) std::cout << "WARNING: you specified --localsearch_nominal_defocus, but there is no rlnTomoNominalDefocus in the STAR file; using min and max defocus instead..." << std::endl;
			localsearch_nominal_defocus_range = 0.;
		}

		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
		{
			FileName fn_mic;
			MDin.getValue(EMDL_MICROGRAPH_NAME, fn_mic);

			fn_mic_given_all.push_back(fn_mic); // Dose weighted image

			if (do_use_without_doseweighting)
				MDin.getValue(EMDL_MICROGRAPH_NAME_WODOSE, fn_mic);
			else if (use_given_ps)
				MDin.getValue(EMDL_CTF_POWER_SPECTRUM, fn_mic);
			fn_mic_ctf_given_all.push_back(fn_mic); // Image for CTF estimation

			int optics_group;
			MDin.getValue(EMDL_IMAGE_OPTICS_GROUP, optics_group);
			optics_group_given_all.push_back(optics_group);

			if (is_tomo)
			{
				RFLOAT exposure = 0.0;
				MDin.getValue(EMDL_MICROGRAPH_PRE_EXPOSURE, exposure);
				pre_exp_given_all.push_back(exposure);
				if (localsearch_nominal_defocus_range > 0.)
				{
					RFLOAT nominal_defocus = 0.0;
					MDin.getValue(EMDL_TOMO_NOMINAL_DEFOCUS, nominal_defocus);
					nom_def_given_all.push_back(-10000. * nominal_defocus); // in positive Angstroms instead of negative um!
				}
			}
		}
	}
	else
	{
		fn_in.globFiles(fn_mic_given_all);
		fn_mic_ctf_given_all = fn_mic_given_all;
		optics_group_given_all.resize(fn_mic_given_all.size(), 1);
		obsModel.opticsMdt.clear();
		obsModel.opticsMdt.addObject();
	}

	// Make sure obsModel.opticsMdt has all the necessary information
	if (!obsModel.opticsMdt.containsLabel(EMDL_CTF_CS))
	{
		if (Cs < 0.)
			REPORT_ERROR("ERROR: the input STAR file does not contain the spherical aberration, and it is not given through --CS.");
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModel.opticsMdt)
		{
			obsModel.opticsMdt.setValue(EMDL_CTF_CS, Cs);
		}
	}
	if (!obsModel.opticsMdt.containsLabel(EMDL_CTF_VOLTAGE))
	{
		if (Voltage < 0.)
			REPORT_ERROR("ERROR: the input STAR file does not contain the acceleration voltage, and it is not given through --HT.");
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModel.opticsMdt)
		{
			obsModel.opticsMdt.setValue(EMDL_CTF_VOLTAGE, Voltage);
		}
	}
	if (!obsModel.opticsMdt.containsLabel(EMDL_CTF_Q0))
	{
		if (AmplitudeConstrast < 0.)
			REPORT_ERROR("ERROR: the input STAR file does not contain the amplitude contrast, and it is not given through --AmpCnst.");
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModel.opticsMdt)
		{
			obsModel.opticsMdt.setValue(EMDL_CTF_Q0, AmplitudeConstrast);
		}
	}
	EMDLabel mylabel = (is_tomo) ? EMDL_TOMO_TILT_SERIES_PIXEL_SIZE : EMDL_MICROGRAPH_PIXEL_SIZE;
	if (!obsModel.opticsMdt.containsLabel(mylabel))
	{
		if (angpix < 0.)
			REPORT_ERROR("ERROR: the input STAR file does not contain the micrograph pixel size, and it is not given through --angpix.");
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModel.opticsMdt)
		{
			obsModel.opticsMdt.setValue(mylabel, angpix);
		}
	}
}

void CtffindRunner::createOutputDirectoriesAndLegacySymlinks()
{
	// Dynamic getcwd (fixes stock 180-byte buffer truncation bug)
	char *cwd_ptr = getcwd(NULL, 0);
	if (cwd_ptr != NULL)
	{
		currdir = std::string(cwd_ptr);
		free(cwd_ptr);
	}
	else
	{
		char fallback[PATH_MAX];
		if (getcwd(fallback, sizeof(fallback)) != NULL)
			currdir = std::string(fallback);
		else
			currdir = ".";
	}
	if (!currdir.empty() && currdir[currdir.length() - 1] != '/')
		currdir += "/";

	// Ensure fn_out exists even if fn_micrographs is empty
	mktree(fn_out);

	FileName prevdir = "";
	std::unordered_set<std::string> created_dirs;
	for (size_t i = 0; i < fn_micrographs.size(); i++)
	{
		FileName myname = fn_micrographs_ctf[i];
		if (do_movie_thon_rings)
			myname = myname.withoutExtension() + movie_rootname;
		FileName output = getOutputFileWithNewUniqueDate(myname, fn_out);
		FileName newdir = output.beforeLastOf("/");
		if (!newdir.empty() && newdir != prevdir)
		{
			if (created_dirs.insert(std::string(newdir)).second)
				mktree(newdir);
			prevdir = newdir;
		}
		// Skip legacy per-micrograph symlinks on CTFFIND 4.1+/5.0+ (reads fn_micrographs_ctf directly across all 5 sites).
		// Keep symlinks ONLY for legacy CTFFIND 3.
		if (!is_ctffind4)
		{
			FileName link_src = (myname.size() > 0 && myname[0] == '/') ? myname : (currdir + myname);
			symlink(link_src, output);
		}
	}
}

void CtffindRunner::initialise(bool is_leader)
{
	relionLiftNofileLimit();
	// Get/resolve CTFFIND executable and probe version once
	resolveCtffindExecutable();

	fn_shell = "/bin/sh";
	char *shell_name = std::getenv("RELION_SHELL");
	if (shell_name != NULL)
		fn_shell = std::string(shell_name);

	probeCtffindExecutable();
	validateCtffindOptions();

	// Make sure fn_out ends with a slash
	if (fn_out[fn_out.length() - 1] != '/')
		fn_out += "/";

	std::vector<FileName> fn_mic_given_all, fn_mic_ctf_given_all;
	std::vector<int> optics_group_given_all;
	std::vector<RFLOAT> pre_exp_given_all, nom_def_given_all;
	loadInputMicrographs(fn_mic_given_all, fn_mic_ctf_given_all, optics_group_given_all,
	                     pre_exp_given_all, nom_def_given_all);

	// Output lists (all micrographs included in output STAR & PDF)
	optics_group_micrographs_all.clear();
	fn_micrographs_all.clear();
	fn_micrographs_ctf_all.clear();
	pre_exposure_micrographs_all.clear();
	nominal_defocus_micrographs_all.clear();
	// Processing lists (micrographs to be estimated in this run)
	optics_group_micrographs.clear();
	fn_micrographs.clear();
	fn_micrographs_ctf.clear();
	pre_exposure_micrographs.clear();
	nominal_defocus_micrographs.clear();
	mic_to_all_idx.clear();

	bool warned = false;
	for (long int imic = 0; imic < (long int)fn_mic_given_all.size(); imic++)
	{
		bool ignore_this = false;
		bool process_this = true;

		if (continue_old)
		{
			FileName fn_microot = fn_mic_ctf_given_all[imic].withoutExtension();
			CtffindMicrographResult tmp_res;
			RFLOAT mic_apix = -1.;
			EMDLabel pix_label = (is_tomo) ? EMDL_TOMO_TILT_SERIES_PIXEL_SIZE : EMDL_MICROGRAPH_PIXEL_SIZE;
			obsModel.opticsMdt.getValue(pix_label, mic_apix, optics_group_given_all[imic] - 1);
			if (getCtffindResults(fn_microot, fn_mic_ctf_given_all[imic], mic_apix, tmp_res, false))
			{
				process_this = false; // already done
			}
		}

		if (do_at_most >= 0 && (long)fn_micrographs.size() >= do_at_most)
		{
			if (process_this)
			{
				ignore_this = true;
				process_this = false;
				if (!warned)
				{
					warned = true;
					std::cout << "NOTE: processing of some micrographs will be skipped as requested by --do_at_most" << std::endl;
				}
			}
		}

		long int all_idx = -1;
		if (!ignore_this)
		{
			all_idx = (long int)fn_micrographs_all.size();
			optics_group_micrographs_all.push_back(optics_group_given_all[imic]);
			fn_micrographs_all.push_back(fn_mic_given_all[imic]);
			fn_micrographs_ctf_all.push_back(fn_mic_ctf_given_all[imic]);
			if (is_tomo)
			{
				pre_exposure_micrographs_all.push_back(pre_exp_given_all[imic]);
				if (!nom_def_given_all.empty())
					nominal_defocus_micrographs_all.push_back(nom_def_given_all[imic]);
			}
		}

		if (process_this)
		{
			optics_group_micrographs.push_back(optics_group_given_all[imic]);
			fn_micrographs.push_back(fn_mic_given_all[imic]);
			fn_micrographs_ctf.push_back(fn_mic_ctf_given_all[imic]);
			mic_to_all_idx.push_back(all_idx);
			if (is_tomo)
			{
				pre_exposure_micrographs.push_back(pre_exp_given_all[imic]);
				if (!nom_def_given_all.empty())
					nominal_defocus_micrographs.push_back(nom_def_given_all[imic]);
			}
		}
	}

	if (is_leader && do_at_most >= 0)
	{
		std::cout << fn_mic_given_all.size() << " micrographs were given but we process only ";
		std::cout << do_at_most << " micrographs as specified in --do_at_most." << std::endl;
	}

	if (is_leader)
	{
		createOutputDirectoriesAndLegacySymlinks();
	}

	if (verb > 0)
	{
		std::cout << " Using CTFFIND executable in: " << fn_ctffind_exe;
		if (ctffind_ver_major > 0)
		{
			std::cout << " (version " << ctffind_ver_major << "." << ctffind_ver_minor << "." << ctffind_ver_patch;
			if (supports_batch_stdin) std::cout << ", persistent --batch-stdin";
			std::cout << ")";
		}
		std::cout << std::endl;
		std::cout << " to estimate CTF parameters for the following micrographs: " << std::endl;
		if (continue_old)
			std::cout << " (skipping all micrographs for which a logfile with Final values already exists " << std::endl;
		for (unsigned int i = 0; i < fn_micrographs.size(); ++i)
			std::cout << "  * " << fn_micrographs[i] << std::endl;
	}
}

std::vector<OpticsCtfParams> CtffindRunner::extractOpticsParams() const
{
	std::vector<OpticsCtfParams> out(fn_micrographs.size());
	EMDLabel pix_label = (is_tomo) ? EMDL_TOMO_TILT_SERIES_PIXEL_SIZE : EMDL_MICROGRAPH_PIXEL_SIZE;
	for (size_t imic = 0; imic < fn_micrographs.size(); imic++)
	{
		int og_idx = optics_group_micrographs[imic] - 1;
		obsModel.opticsMdt.getValue(EMDL_CTF_CS, out[imic].Cs, og_idx);
		obsModel.opticsMdt.getValue(EMDL_CTF_VOLTAGE, out[imic].Voltage, og_idx);
		obsModel.opticsMdt.getValue(EMDL_CTF_Q0, out[imic].AmplitudeContrast, og_idx);
		obsModel.opticsMdt.getValue(pix_label, out[imic].angpix, og_idx);
	}
	return out;
}

CtffindBatchWorker* CtffindRunner::spawnBatchWorker(int inner_threads) const
{
	if (!supports_batch_stdin || fn_ctffind_exe.empty())
		return NULL;

	std::vector<std::string> argv_str;
	argv_str.push_back(fn_ctffind_exe);
	argv_str.push_back("--batch-stdin");
	if (use_given_ps)
		argv_str.push_back("--amplitude-spectrum-input");
	if (ctffind_ver_major >= 5 || (ctffind_ver_major == 4 && ctffind_ver_minor == 1 && ctffind_ver_patch >= 12))
	{
		argv_str.push_back("-j");
		argv_str.push_back(std::to_string(std::max(1, inner_threads)));
	}

	pid_t pid = -1;
	int fd_in = -1, fd_out = -1;
	if (!spawnWithPipes(argv_str, inner_threads, false, pid, fd_in, fd_out))
		return NULL;

	CtffindBatchWorker *w = new CtffindBatchWorker();
	w->pid = pid;
	w->fd_in = fd_in;
	w->fd_out = fd_out;
	w->inner_threads = std::max(1, inner_threads);
	w->pid_reg_slot = registerChildPid(pid);
	return w;
}

void CtffindRunner::destroyBatchWorker(CtffindBatchWorker *worker) const
{
	if (worker == NULL) return;
	if (worker->fd_in >= 0)
	{
		close(worker->fd_in);
		worker->fd_in = -1;
	}
	if (worker->fd_out >= 0)
	{
		close(worker->fd_out);
		worker->fd_out = -1;
	}
	if (worker->pid > 0)
	{
		int status = 0;
		bool reaped = false;
		// Bounded wait for graceful EOF exit (~2s), then SIGTERM (~1s), then SIGKILL
		for (int i = 0; i < 200; i++)
		{
			pid_t r = waitpid(worker->pid, &status, WNOHANG);
			if (r == worker->pid || (r < 0 && errno != EINTR)) { reaped = true; break; }
			usleep(10000);
		}
		if (!reaped)
		{
			kill(worker->pid, SIGTERM);
			for (int i = 0; i < 100; i++)
			{
				pid_t r = waitpid(worker->pid, &status, WNOHANG);
				if (r == worker->pid || (r < 0 && errno != EINTR)) { reaped = true; break; }
				usleep(10000);
			}
		}
		if (!reaped)
		{
			kill(worker->pid, SIGKILL);
			while (waitpid(worker->pid, &status, 0) < 0)
			{
				if (errno != EINTR) break;
			}
		}
		unregisterChildPid(worker->pid_reg_slot);
		worker->pid_reg_slot = -1;
		worker->pid = -1;
	}
	delete worker;
}

void CtffindRunner::run()
{
	in_memory_results.clear();

	if (!do_only_join_results && !fn_micrographs.empty())
	{
		const long int n_mics = (long int)fn_micrographs.size();
		const int barstep = XMIPP_MAX(1, (int)(n_mics / 60));
		if (verb > 0)
		{
			if (is_ctffind5 || ctffind_ver_major >= 5)
				std::cout << " Estimating CTF parameters using CTFFIND 5.0 (Elferich, Kong, Zivanov & Grigorieff) ..." << std::endl;
			else if (is_ctffind4)
				std::cout << " Estimating CTF parameters using Alexis Rohou's and Niko Grigorieff's CTFFIND4.1 ..." << std::endl;
			else
				std::cout << " Estimating CTF parameters using Niko Grigorieff's CTFFIND ..." << std::endl;
			init_progress_bar(n_mics);
		}

		// Pre-extract immutable optics parameters before parallel execution (eliminates member data race)
		const std::vector<OpticsCtfParams> optics_params = extractOpticsParams();

		if (is_ctffind4)
		{
			initStageDir();
			in_memory_results.resize(fn_micrographs_all.size());
			for (size_t i = 0; i < in_memory_results.size(); i++)
				initEmptyResult(in_memory_results[i], (long int)i);

			const int total_threads = std::max(1, nr_threads);
			const int n_workers     = std::min<int>(total_threads, (int)n_mics);
			const int inner_threads = std::max(1, total_threads / n_workers);
			const int io_slots      = getCtffindIoThreads();

			sem_t local_io_sem;
			sem_init(&local_io_sem, 0, (unsigned int)io_slots);

			// Spawn ALL persistent --batch-stdin workers sequentially on the main thread BEFORE #pragma omp parallel!
			std::vector<CtffindBatchWorker*> workers((size_t)n_workers, NULL);
			if (supports_batch_stdin)
			{
				for (int w = 0; w < n_workers; w++)
					workers[w] = spawnBatchWorker(inner_threads);
			}

			std::atomic<long int> next_mic(0);
			std::atomic<long int> done_mics(0);
			std::atomic<int>      aborted(0);
			std::atomic<bool>     has_error(false);
			std::exception_ptr    caught_ex;

#pragma omp parallel num_threads(n_workers) if(n_workers > 1)
			{
				int tid = 0;
#ifdef _OPENMP
				tid = omp_get_thread_num();
#endif
				CtffindBatchWorker *my_worker = (tid < n_workers) ? workers[tid] : NULL;
				while (true)
				{
					if (aborted.load(std::memory_order_relaxed) || has_error.load(std::memory_order_relaxed))
						break;
					long int imic = next_mic.fetch_add(1, std::memory_order_relaxed);
					if (imic >= n_mics)
						break;

					if (tid == 0 && pipeline_control_check_abort_job())
					{
						aborted.store(1, std::memory_order_relaxed);
						break;
					}

					try
					{
						CtffindMicrographResult res;
						initEmptyResult(res, mic_to_all_idx[imic]);
						executeCtffind4(imic, optics_params[imic], tid, inner_threads, my_worker, &local_io_sem, &res);

						if (res.valid && res.orig_index >= 0 && res.orig_index < (long int)in_memory_results.size())
							in_memory_results[res.orig_index] = res;

						long int finished = done_mics.fetch_add(1, std::memory_order_relaxed) + 1;
						if (verb > 0 && (finished % barstep == 0 || finished == n_mics))
						{
#pragma omp critical(ctffind_progress_bar)
							{
								progress_bar(finished);
							}
						}
					}
					catch (...)
					{
#pragma omp critical(ctffind_omp_err)
						{
							if (!has_error.load(std::memory_order_relaxed))
							{
								caught_ex = std::current_exception();
								has_error.store(true, std::memory_order_relaxed);
							}
						}
						break;
					}
				}
				if (tid < n_workers)
					workers[tid] = my_worker;
			}

			// Reap all persistent workers cleanly after the parallel region
			for (int w = 0; w < n_workers; w++)
			{
				destroyBatchWorker(workers[w]);
				workers[w] = NULL;
			}
			sem_destroy(&local_io_sem);
			cleanupStageDir();

			if (caught_ex)
			{
				std::rethrow_exception(caught_ex);
			}

			if (aborted.load(std::memory_order_relaxed))
			{
				exit(RELION_EXIT_ABORTED);
			}
		}
		else
		{
			// Legacy CTFFIND 3 serial path (100% stock behavior)
			for (long int imic = 0; imic < n_mics; imic++)
			{
				if (pipeline_control_check_abort_job())
					exit(RELION_EXIT_ABORTED);

				Cs = optics_params[imic].Cs;
				Voltage = optics_params[imic].Voltage;
				AmplitudeConstrast = optics_params[imic].AmplitudeContrast;
				angpix = optics_params[imic].angpix;

				executeCtffind3(imic);

				if (verb > 0 && imic % barstep == 0)
					progress_bar(imic);
			}
		}

		if (verb > 0)
			progress_bar(n_mics);
	}

	joinCtffindResults();
}

void CtffindRunner::joinCtffindResults()
{
	long int barstep = XMIPP_MAX(1, (long int)(fn_micrographs_all.size() / 60));
	if (verb > 0)
	{
		std::cout << " Generating joint STAR file ... " << std::endl;
		init_progress_bar(fn_micrographs_all.size());
	}

	const bool have_cached_results = (in_memory_results.size() == fn_micrographs_all.size());
	EMDLabel pix_label = (is_tomo) ? EMDL_TOMO_TILT_SERIES_PIXEL_SIZE : EMDL_MICROGRAPH_PIXEL_SIZE;

	MetaDataTable MDctf;
	for (long int imic = 0; imic < (long int)fn_micrographs_all.size(); imic++)
	{
		FileName fn_microot = fn_micrographs_ctf_all[imic].withoutExtension();
		CtffindMicrographResult res;
		initEmptyResult(res, imic);

		bool has_this_ctf = false;
		if (have_cached_results && in_memory_results[imic].valid)
		{
			res = in_memory_results[imic];
			has_this_ctf = true;
		}
		else
		{
			RFLOAT mic_apix = -1.;
			obsModel.opticsMdt.getValue(pix_label, mic_apix, optics_group_micrographs_all[imic] - 1);
			has_this_ctf = getCtffindResults(fn_microot, fn_micrographs_ctf_all[imic], mic_apix, res, true);
		}

		if (!has_this_ctf)
		{
			std::cerr << " WARNING: skipping, since cannot get CTF values for " << fn_micrographs_all[imic] << std::endl;
		}
		else
		{
			FileName fn_root = getOutputFileWithNewUniqueDate(fn_microot, fn_out);
			FileName fn_ctf = fn_root + ".ctf:mrc";
			MDctf.addObject();

			if (do_use_without_doseweighting)
				MDctf.setValue(EMDL_MICROGRAPH_NAME_WODOSE, fn_micrographs_ctf_all[imic]);
			MDctf.setValue(EMDL_MICROGRAPH_NAME, fn_micrographs_all[imic]);
			MDctf.setValue(EMDL_IMAGE_OPTICS_GROUP, optics_group_micrographs_all[imic]);
			MDctf.setValue(EMDL_CTF_IMAGE, fn_ctf);
			MDctf.setValue(EMDL_CTF_DEFOCUSU, (RFLOAT)res.defU);
			MDctf.setValue(EMDL_CTF_DEFOCUSV, (RFLOAT)res.defV);
			MDctf.setValue(EMDL_CTF_ASTIGMATISM, (RFLOAT)fabs(res.defU - res.defV));
			MDctf.setValue(EMDL_CTF_DEFOCUS_ANGLE, (RFLOAT)res.defAng);
			RFLOAT cc_val = std::isfinite(res.CC) ? (RFLOAT)res.CC : (RFLOAT)0.0; // GCTF might return NaN
			MDctf.setValue(EMDL_CTF_FOM, cc_val);
			if (fabs(res.maxres + 999.) > 0.)
			{
				// Put an upper limit on maxres, as gCtf may put 999. now max is 25.
				MDctf.setValue(EMDL_CTF_MAXRES, (RFLOAT)XMIPP_MIN(25., res.maxres));
			}
			if (fabs(res.phaseshift + 999.) > 0.)
				MDctf.setValue(EMDL_CTF_PHASESHIFT, (RFLOAT)res.phaseshift);
			if (fabs(res.valscore + 999.) > 0.)
				MDctf.setValue(EMDL_CTF_VALIDATIONSCORE, (RFLOAT)res.valscore);

			MDctf.setValue(EMDL_CTF_ICERINGDENSITY, (RFLOAT)res.icering);
			if (use_given_ps && do_extra_ice)
			{
				MDctf.setValue(EMDL_CTF_ICERINGPOWERFRACTION, (RFLOAT)res.icepowerfrac);
				MDctf.setValue(EMDL_CTF_ICERINGKURTOSIS, (RFLOAT)res.icekurtosis);
			}

			// CTFFIND 4.1.15+/5.0+ tilt & ice thickness columns ONLY when enabled & parsed
			if (do_tilt_search && res.has_tilt)
			{
				MDctf.setValue(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION, (RFLOAT)res.tilt_axis);
				MDctf.setValue(EMDL_MICROGRAPH_TILT_ANGLE, (RFLOAT)res.tilt_angle);
			}
			if (do_thickness && res.has_thickness)
			{
				MDctf.setValue(EMDL_MICROGRAPH_ICE_THICKNESS, (RFLOAT)res.ice_thickness);
			}

			if (is_tomo)
			{
				RFLOAT pre_exp = (imic < (long int)pre_exposure_micrographs_all.size()) ? pre_exposure_micrographs_all[imic] : 0.;
				MDctf.setValue(EMDL_MICROGRAPH_PRE_EXPOSURE, pre_exp);
			}
		}

		if (verb > 0 && imic % barstep == 0) progress_bar(imic);
	}
	if (MDctf.isEmpty())
		REPORT_ERROR((std::string)fn_ctffind_exe + " failed to estimate CTF parameters for any micrograph, exiting...");

	if (is_tomo)
	{
		tomogramSet.convertBackFromSingleMetaDataTable(MDctf);
		tomogramSet.write(fn_out + "tilt_series_ctf.star");

		if (verb > 0) std::cout << " Saving a file called " << fn_out << "power_spectra_fits.star for visualisation of Thon ring fits..." << std::endl;
		MetaDataTable MDpower;
		for (long int t = 0; t < (long int)tomogramSet.tomogramTables.size(); t++)
		{
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(tomogramSet.tomogramTables[t])
			{
				MDpower.addObject(tomogramSet.tomogramTables[t].getObject(current_object));
			}
		}
		MDpower.deactivateLabel(EMDL_MICROGRAPH_NAME);
		MDpower.deactivateLabel(EMDL_MICROGRAPH_MOVIE_NAME);
		MDpower.write(fn_out + "power_spectra_fits.star");
	}
	else
	{
		obsModel.save(MDctf, fn_out + "micrographs_ctf.star", "micrographs");
	}

	if (verb > 0)
	{
		progress_bar(fn_micrographs_all.size());
		if (is_tomo) std::cout << " Done! Written out: " << fn_out << "tilt_series_ctf.star" << std::endl;
		else std::cout << " Done! Written out: " << fn_out << "micrographs_ctf.star" << std::endl;
	}

	if (verb > 0)
	{
		std::cout << " Now generating logfile.pdf ... " << std::endl;
	}

	std::vector<EMDLabel> plot_labels;
	plot_labels.push_back(EMDL_CTF_DEFOCUSU);
	plot_labels.push_back(EMDL_CTF_DEFOCUS_ANGLE);
	plot_labels.push_back(EMDL_CTF_ASTIGMATISM);
	plot_labels.push_back(EMDL_CTF_MAXRES);
	plot_labels.push_back(EMDL_CTF_PHASESHIFT);
	plot_labels.push_back(EMDL_CTF_FOM);
	plot_labels.push_back(EMDL_CTF_VALIDATIONSCORE);
	plot_labels.push_back(EMDL_CTF_ICERINGDENSITY);
	if (use_given_ps)
	{
		plot_labels.push_back(EMDL_CTF_ICERINGPOWERFRACTION);
		plot_labels.push_back(EMDL_CTF_ICERINGKURTOSIS);
	}
	if (do_tilt_search)
	{
		plot_labels.push_back(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION);
		plot_labels.push_back(EMDL_MICROGRAPH_TILT_ANGLE);
	}
	if (do_thickness)
	{
		plot_labels.push_back(EMDL_MICROGRAPH_ICE_THICKNESS);
	}

	FileName fn_eps, fn_eps_root = fn_out + "micrographs_ctf";
	std::vector<FileName> all_fn_eps;
	for (size_t i = 0; i < plot_labels.size(); i++)
	{
		EMDLabel label = plot_labels[i];
		if (MDctf.containsLabel(label))
		{
			// Values for all micrographs
			CPlot2D *plot2Db = new CPlot2D(EMDL::label2Str(label) + " for all micrographs");
			MDctf.addToCPlot2D(plot2Db, EMDL_UNDEFINED, label, 1.);
			plot2Db->SetDrawLegend(false);
			fn_eps = fn_eps_root + "_all_" + EMDL::label2Str(label) + ".eps";
			plot2Db->OutputPostScriptPlot(fn_eps);
			all_fn_eps.push_back(fn_eps);
			delete plot2Db;
			if (MDctf.numberOfObjects() > 3)
			{
				// Histogram
				std::vector<RFLOAT> histX, histY;
				CPlot2D *plot2D = new CPlot2D("");
				if (label == EMDL_CTF_ICERINGKURTOSIS) MDctf.columnHistogram(label, histX, histY, 0, plot2D, -1, -1, 6);
				else MDctf.columnHistogram(label, histX, histY, 0, plot2D);
				fn_eps = fn_eps_root + "_hist_" + EMDL::label2Str(label) + ".eps";
				plot2D->OutputPostScriptPlot(fn_eps);
				all_fn_eps.push_back(fn_eps);
				delete plot2D;
			}
		}
	}
	joinMultipleEPSIntoSinglePDF(fn_out + "logfile.pdf", all_fn_eps);

	if (verb > 0)
	{
		std::cout << " Done! Written out: " << fn_out << "logfile.pdf" << std::endl;
	}
}

void CtffindRunner::getMySearchParameters(long int imic, RFLOAT &my_def_min, RFLOAT &my_def_max, RFLOAT &my_maxres) const
{
	my_maxres = resol_max;
	my_def_min = min_defocus;
	my_def_max = max_defocus;

	if (!is_tomo) return;

	if (bfactor_dose > 0. && imic < (long int)pre_exposure_micrographs.size())
	{
		RFLOAT mydose = pre_exposure_micrographs[imic];
		my_maxres = resol_max * exp(mydose / bfactor_dose);
		my_maxres = XMIPP_MIN(my_maxres, resol_min * 0.9);
	}

	if (localsearch_nominal_defocus_range > 0. && imic < (long int)nominal_defocus_micrographs.size())
	{
		RFLOAT nom = nominal_defocus_micrographs[imic];
		my_def_min = XMIPP_MAX(min_defocus, nom - localsearch_nominal_defocus_range);
		my_def_max = XMIPP_MIN(max_defocus, nom + localsearch_nominal_defocus_range);
		if (my_def_min >= my_def_max)
		{
			my_def_min = min_defocus;
			my_def_max = max_defocus;
		}
	}
}

void CtffindRunner::executeCtffind3(long int imic)
{
	FileName fn_mic = getOutputFileWithNewUniqueDate(fn_micrographs_ctf[imic], fn_out);
	FileName fn_root = fn_mic.withoutExtension();
	FileName fn_script = fn_root + "_ctffind3.com";
	FileName fn_log = fn_root + "_ctffind3.log";
	FileName fn_ctf = fn_root + ".ctf";
	FileName fn_mic_win;

	RFLOAT my_min_defocus, my_max_defocus, my_maxres;
	getMySearchParameters(imic, my_min_defocus, my_max_defocus, my_maxres);

	std::ofstream fh;
	fh.open((fn_script).c_str(), std::ios::out);
	if (!fh)
		REPORT_ERROR((std::string)"CtffindRunner::execute_ctffind cannot create file: " + fn_script);

	if (ctf_win > 0)
	{
		fn_mic_win = fn_root + "_win.mrc";
		Image<RFLOAT> I;
		I.read(fn_mic);
		I().setXmippOrigin();
		I().window(FIRST_XMIPP_INDEX(ctf_win), FIRST_XMIPP_INDEX(ctf_win), LAST_XMIPP_INDEX(ctf_win), LAST_XMIPP_INDEX(ctf_win));
		RFLOAT avg, stddev, minval, maxval;
		I().computeStats(avg, stddev, minval, maxval);
		I.MDMainHeader.setValue(EMDL_IMAGE_STATS_MIN, minval);
		I.MDMainHeader.setValue(EMDL_IMAGE_STATS_MAX, maxval);
		I.MDMainHeader.setValue(EMDL_IMAGE_STATS_AVG, avg);
		I.MDMainHeader.setValue(EMDL_IMAGE_STATS_STDDEV, stddev);
		I.write(fn_mic_win);
	}
	else
		fn_mic_win = fn_mic;

	std::string ctffind4_options = (is_ctffind4) ? " --omp-num-threads " + integerToString(nr_threads) + " --old-school-input-ctffind4 " : "";

	fh << "#!/usr/bin/env " << fn_shell << std::endl;
	fh << fn_ctffind_exe << ctffind4_options << " > " << fn_log << " << EOF" << std::endl;
	if (do_movie_thon_rings)
		fh << fn_mic_win.withoutExtension() + movie_rootname << std::endl;
	else
		fh << fn_mic_win << std::endl;
	fh << fn_ctf << std::endl;
	fh << Cs << ", " << Voltage << ", " << AmplitudeConstrast << ", 10000, " << angpix << std::endl;
	fh << box_size << ", " << resol_min << ", " << my_maxres << ", " << my_min_defocus << ", " << my_max_defocus << ", " << step_defocus << ", " << amount_astigmatism << std::endl;
	if (is_ctffind4)
	{
		if (do_movie_thon_rings)
			fh << " 1  " << integerToString(avg_movie_frames) << std::endl;
		else
			fh << " 0  1" << std::endl;
		if (do_phaseshift)
			fh << " 1, " << DEG2RAD(phase_min) << ", " << DEG2RAD(phase_max) << ", " << DEG2RAD(phase_step) << std::endl;
		else
			fh << " 0, 0, 3.15, 0.2" << std::endl;
	}
	fh << "EOF" << std::endl;
	fh.close();

	std::string command = fn_shell + " " + fn_script;
	if (system(command.c_str()))
		std::cerr << "WARNING: there was an error in executing: " << command << std::endl;

	if (ctf_win > 0)
	{
		if (remove(fn_mic_win.c_str()) != 0)
			std::cerr << "WARNING: there was an error deleting windowed micrograph file " << fn_mic_win << std::endl;
	}
}

void CtffindRunner::executeCtffind4(long int imic)
{
	OpticsCtfParams opt;
	opt.Cs = Cs;
	opt.Voltage = Voltage;
	opt.AmplitudeContrast = AmplitudeConstrast;
	opt.angpix = angpix;
	CtffindBatchWorker *no_worker = NULL;
	executeCtffind4(imic, opt, 0, std::max(1, nr_threads), no_worker, NULL, NULL);
}

bool CtffindRunner::executeCtffind4(long int imic,
                                    const OpticsCtfParams &opt,
                                    int worker_slot,
                                    int inner_threads,
                                    CtffindBatchWorker *&batch_worker,
                                    sem_t *io_sem,
                                    CtffindMicrographResult *result_out)
{
	// Final output paths on NAS (no legacy symlink required; read directly from fn_micrographs_ctf[imic])
	const FileName fn_orig_input = do_movie_thon_rings
		? (fn_micrographs_ctf[imic].withoutExtension() + movie_rootname)
		: fn_micrographs_ctf[imic];
	const FileName fn_out_placeholder = getOutputFileWithNewUniqueDate(fn_micrographs_ctf[imic], fn_out);
	const FileName fn_root = fn_out_placeholder.withoutExtension();
	const FileName fn_log  = fn_root + "_ctffind4.log";
	const FileName fn_ctf  = fn_root + ".ctf";
	const FileName fn_txt  = fn_root + ".txt";
	const FileName fn_avrot = fn_root + "_avrot.txt";

	RFLOAT my_min_defocus, my_max_defocus, my_maxres;
	getMySearchParameters(imic, my_min_defocus, my_max_defocus, my_maxres);

	// Stage per-micrograph outputs in /dev/shm/rctffind_<uid>_<pid>/ (or /tmp fallback)
	const bool use_stage = !stage_dir.empty();
	const int  track_base = (worker_slot >= 0 && (worker_slot + 1) * kFilesPerWorkerSlot <= kMaxTrackedFileSlots)
		? (worker_slot * kFilesPerWorkerSlot) : -1;

	std::string stage_root;
	std::string staged_ctf, staged_txt, staged_avrot;
	if (use_stage)
	{
		std::ostringstream oss;
		oss << stage_dir << "/w" << worker_slot << "_m" << imic;
		stage_root   = oss.str();
		staged_ctf   = stage_root + ".ctf";
		staged_txt   = stage_root + ".txt";
		staged_avrot = stage_root + "_avrot.txt";
		if (track_base >= 0)
		{
			trackStageFile(track_base + 0, staged_ctf);
			trackStageFile(track_base + 1, staged_txt);
			trackStageFile(track_base + 2, staged_avrot);
		}
	}
	else
	{
		stage_root   = std::string(fn_root);
		staged_ctf   = std::string(fn_ctf);
		staged_txt   = std::string(fn_txt);
		staged_avrot = std::string(fn_avrot);
	}

	// Prepare input path (under bounded 4-slot NAS IO semaphore)
	std::string input_for_ctffind = std::string(fn_orig_input);
	std::string temp_input_file;
	bool        input_was_staged = false;
	bool        hold_io_during_ctffind = false;

	int    ctf_boxsize = (int)box_size;
	RFLOAT ctf_angpix  = opt.angpix;

	{
		SemGuard io_guard(io_sem);

		if (ctf_win > 0)
		{
			// Site 1: Read directly from fn_micrographs_ctf[imic] (no symlink), write windowed MRC to stage dir
			temp_input_file = use_stage ? (stage_root + "_win.mrc") : (std::string(fn_root) + "_win.mrc");
			if (track_base >= 0) trackStageFile(track_base + 3, temp_input_file);

			Image<RFLOAT> I;
			I.read(fn_micrographs_ctf[imic]);
			I().setXmippOrigin();
			I().window(FIRST_XMIPP_INDEX(ctf_win), FIRST_XMIPP_INDEX(ctf_win), LAST_XMIPP_INDEX(ctf_win), LAST_XMIPP_INDEX(ctf_win));
			RFLOAT avg, stddev, minval, maxval;
			I().computeStats(avg, stddev, minval, maxval);
			I.MDMainHeader.setValue(EMDL_IMAGE_STATS_MIN, minval);
			I.MDMainHeader.setValue(EMDL_IMAGE_STATS_MAX, maxval);
			I.MDMainHeader.setValue(EMDL_IMAGE_STATS_AVG, avg);
			I.MDMainHeader.setValue(EMDL_IMAGE_STATS_STDDEV, stddev);
			I.write(temp_input_file);

			input_for_ctffind = temp_input_file;
			input_was_staged  = true;
		}
		else if (use_stage && stage_on_shm && !do_movie_thon_rings)
		{
			// Stage input micrograph/PS sequentially from NAS -> /dev/shm under 4-slot IO cap
			struct stat st;
			if (stat(fn_orig_input.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
			    st.st_size > 0 && (uint64_t)st.st_size <= kMaxInputStageFileBytes &&
			    hasShmSpace(stage_dir, (uint64_t)st.st_size + kShmSafetyMarginBytes))
			{
				std::string ext = fn_orig_input.getExtension();
				if (ext.empty()) ext = "mrc";
				temp_input_file = stage_root + "_in." + ext;
				if (track_base >= 0) trackStageFile(track_base + 4, temp_input_file);
				if (copyFileBuffered(fn_orig_input, temp_input_file))
				{
					input_for_ctffind = temp_input_file;
					input_was_staged  = true;
				}
				else
				{
					untrackAndUnlinkStageFile(track_base >= 0 ? (track_base + 4) : -1, temp_input_file);
					temp_input_file.clear();
				}
			}
		}

		// Site 2: Header read when --use_given_ps (read from staged /dev/shm copy if staged, else direct NAS path)
		if (use_given_ps)
		{
			Image<RFLOAT> Ihead;
			Ihead.read(input_for_ctffind, false);
			ctf_boxsize = XSIZE(Ihead());
			ctf_angpix  = Ihead.samplingRateX();
		}

		// If full micrograph wasn't staged into /dev/shm, throttle CTFFIND's direct NAS read via io_sem
		if (!input_was_staged && !use_given_ps)
		{
			hold_io_during_ctffind = true;
		}
		if (!hold_io_during_ctffind)
		{
			io_guard.unlock();
		}

		// Build exact version-gated interactive prompt for CTFFIND 4.1+/5.0+ (Sites 3 & 4)
		std::ostringstream prompt;
		prompt.imbue(std::locale::classic());
		prompt << std::setprecision(10);
		if (do_movie_thon_rings)
		{
			prompt << input_for_ctffind << "\n";
			prompt << "yes\n";
			prompt << avg_movie_frames << "\n";
		}
		else
		{
			prompt << input_for_ctffind << "\n";
		}
		prompt << staged_ctf << "\n";
		prompt << ctf_angpix << "\n";
		prompt << opt.Voltage << "\n";
		prompt << opt.Cs << "\n";
		prompt << opt.AmplitudeContrast << "\n";
		prompt << ctf_boxsize << "\n";
		prompt << resol_min << "\n";
		prompt << my_maxres << "\n";
		prompt << my_min_defocus << "\n";
		prompt << my_max_defocus << "\n";
		prompt << step_defocus << "\n";
		// Do you know what astigmatism is present?
		prompt << "no\n";
		// Slower, more exhaustive search? (RELION --fast_search controls this prompt ONLY, never CTFFIND CLI --fast!)
		prompt << (!do_fast_search ? "yes\n" : "no\n");
		// Use a restraint on astigmatism?
		prompt << "yes\n";
		// Expected (tolerated) astigmatism
		prompt << amount_astigmatism << "\n";
		// Additional phase shift?
		if (do_phaseshift)
		{
			prompt << "yes\n";
			prompt << DEG2RAD(phase_min) << "\n";
			prompt << DEG2RAD(phase_max) << "\n";
			prompt << DEG2RAD(phase_step) << "\n";
		}
		else
		{
			prompt << "no\n";
		}
		// Version-gated sample tilt prompt: 4.0-4.1.14 -> omitted; 4.1.15-4.1.16 & 5.0+ -> iff !do_phaseshift
		if (ctffindHasTiltPrompt())
		{
			prompt << (do_tilt_search ? "yes\n" : "no\n");
		}
		// Version-gated sample thickness prompt: 5.0.0+ -> always present
		if (ctffindHasThicknessPrompt())
		{
			if (do_thickness)
			{
				prompt << "yes\n";
				prompt << (thickness_1d ? "yes\n" : "no\n");
				prompt << (thickness_2d ? "yes\n" : "no\n");
				prompt << thickness_res_min << "\n";
				prompt << thickness_res_max << "\n";
				prompt << (thickness_rounded_square ? "yes\n" : "no\n");
				prompt << (thickness_downweight ? "yes\n" : "no\n");
			}
			else
			{
				prompt << "no\n";
			}
		}
		// Set expert options?
		prompt << "no\n";

		const std::string prompt_str = prompt.str();
		std::string captured_log;
		int job_status = -1;
		bool ran_ok = false;

		// Dispatch via persistent --batch-stdin worker when available, else one-shot posix_spawnp (ZERO fork / ZERO .com)
		if (supports_batch_stdin)
		{
			if (batch_worker == NULL)
				batch_worker = spawnBatchWorker(inner_threads);

			if (batch_worker != NULL)
			{
				bool worker_died = false;
				ran_ok = runPersistentBatchJob(batch_worker, prompt_str, captured_log, job_status, worker_died);
				if (worker_died)
				{
					destroyBatchWorker(batch_worker);
					batch_worker = NULL;
					// If worker died BEFORE emitting a sentinel (e.g. unexpected crash), respawn and retry once
					if (!ran_ok)
					{
						batch_worker = spawnBatchWorker(inner_threads);
						if (batch_worker != NULL)
						{
							bool died_again = false;
							ran_ok = runPersistentBatchJob(batch_worker, prompt_str, captured_log, job_status, died_again);
							if (died_again)
							{
								destroyBatchWorker(batch_worker);
								batch_worker = NULL;
							}
						}
					}
				}
			}
		}

		if (!ran_ok)
		{
			std::vector<std::string> argv_str;
			argv_str.push_back(fn_ctffind_exe);
			if (use_given_ps)
				argv_str.push_back("--amplitude-spectrum-input");
			if (ctffind_ver_major >= 5 || (ctffind_ver_major == 4 && ctffind_ver_minor == 1 && ctffind_ver_patch >= 12))
			{
				argv_str.push_back("-j");
				argv_str.push_back(std::to_string(std::max(1, inner_threads)));
			}
			ran_ok = runOneShotProcess(argv_str, inner_threads, prompt_str, false, captured_log, job_status);
		}

		if (hold_io_during_ctffind)
		{
			io_guard.unlock();
		}

		if (!ran_ok || job_status != 0)
		{
			std::cerr << "WARNING: CTFFIND execution returned status " << job_status
			          << " for micrograph " << fn_micrographs_ctf[imic] << std::endl;
		}

		// Parse results directly from staged /dev/shm files BEFORE removing them (zero NAS re-read!)
		bool parsed_ok = false;
		if (result_out != NULL)
		{
			parsed_ok = parseCtffind4Files(staged_txt, staged_avrot,
			                               input_was_staged ? FileName(input_for_ctffind) : fn_micrographs_ctf[imic],
			                               opt.angpix, *result_out, false);
		}

		// Rewrite staged /dev/shm paths back to final NAS fn_orig_input / fn_root inside log & text files.
		// IMPORTANT: replace the longer input_for_ctffind BEFORE its prefix stage_root!
		if (use_stage)
		{
			if (input_was_staged)
			{
				replaceAllInPlace(captured_log, input_for_ctffind, std::string(fn_orig_input));
				size_t s1 = input_for_ctffind.find_last_of('/');
				std::string stage_base = (s1 == std::string::npos) ? input_for_ctffind : input_for_ctffind.substr(s1 + 1);
				std::string orig_s(fn_orig_input);
				size_t s2 = orig_s.find_last_of('/');
				std::string orig_base = (s2 == std::string::npos) ? orig_s : orig_s.substr(s2 + 1);
				replaceAllInPlace(captured_log, "File name: " + stage_base, "File name: " + orig_base);
			}
			replaceAllInPlace(captured_log, stage_root, std::string(fn_root));

			// Flush staged outputs atomically to final NAS paths (.ctf, .txt, _avrot.txt BEFORE _ctffind4.log!)
			if (exists(staged_ctf))
				copyFileAtomic(staged_ctf, fn_ctf, worker_slot);
			if (exists(staged_txt))
				copyTextFileRewrittenAtomic(staged_txt, fn_txt,
				                            input_was_staged ? input_for_ctffind : "", std::string(fn_orig_input),
				                            stage_root, std::string(fn_root), worker_slot);
			if (exists(staged_avrot))
				copyTextFileRewrittenAtomic(staged_avrot, fn_avrot,
				                            input_was_staged ? input_for_ctffind : "", std::string(fn_orig_input),
				                            stage_root, std::string(fn_root), worker_slot);
		}

		// Write final _ctffind4.log atomically (after .ctf/.txt/_avrot.txt so --only_do_unfinished sees complete outputs)
		writeStringAtomic(fn_log, captured_log, worker_slot);

		// Immediately unlink all staged files for this micrograph
		if (use_stage)
		{
			untrackAndUnlinkStageFile(track_base >= 0 ? (track_base + 0) : -1, staged_ctf);
			untrackAndUnlinkStageFile(track_base >= 0 ? (track_base + 1) : -1, staged_txt);
			untrackAndUnlinkStageFile(track_base >= 0 ? (track_base + 2) : -1, staged_avrot);
		}
		if (!temp_input_file.empty())
		{
			int inp_slot = (ctf_win > 0) ? 3 : 4;
			untrackAndUnlinkStageFile(track_base >= 0 ? (track_base + inp_slot) : -1, temp_input_file);
		}

		return parsed_ok;
	}
}

bool CtffindRunner::parseCtffind4Files(const FileName &fn_txt,
                                       const FileName &fn_avrot,
                                       const FileName &fn_ps_orig,
                                       RFLOAT opt_angpix,
                                       CtffindMicrographResult &res,
                                       bool do_warn) const
{
	std::ifstream in2(fn_txt.data(), std::ios_base::in);
	if (in2.fail())
		return false;

	bool Final_is_found = false;
	bool Cs_is_found = false;
	std::string line;
	std::vector<std::string> words;

	while (getline(in2, line, '\n'))
	{
		if (line.find("acceleration voltage:") != std::string::npos)
		{
			Cs_is_found = true;
			tokenize(line, words);
			if (words.size() < 19)
				REPORT_ERROR("ERROR: Unexpected number of words on data line with acceleration voltage in " + fn_txt);
			res.CS      = textToFloat(words[13]);
			res.HT      = textToFloat(words[8]);
			res.AmpCnst = textToFloat(words[18]);
			res.DStep   = textToFloat(words[3]);
			res.XMAG    = 10000.;
		}
		else if (line.find("Columns: ") != std::string::npos)
		{
			getline(in2, line, '\n');
			tokenize(line, words);
			if (words.size() < 7)
				REPORT_ERROR("ERROR: Unexpected number of words on data line below Columns line in " + fn_txt);
			Final_is_found = true;
			res.defU   = textToFloat(words[1]);
			res.defV   = textToFloat(words[2]);
			res.defAng = textToFloat(words[3]);
			if (do_phaseshift)
				res.phaseshift = RAD2DEG(textToFloat(words[4]));
			res.CC = textToFloat(words[5]);
			if (words[6] == "inf" || words[6] == "Inf" || words[6] == "INF")
				res.maxres = 999.;
			else
				res.maxres = textToFloat(words[6]);

			// Parse CTFFIND 4.1.15+/5.0+ columns #8/#9 (tilt) and #10 (ice thickness [A]) when enabled & present
			if (do_tilt_search && words.size() >= 9)
			{
				double tax = textToFloat(words[7]);
				double tang = textToFloat(words[8]);
				if (std::isfinite(tax) && std::isfinite(tang))
				{
					res.tilt_axis = tax;
					res.tilt_angle = tang;
					res.has_tilt = 1;
				}
			}
			if (do_thickness && words.size() >= 10)
			{
				double thick = textToFloat(words[9]);
				if (std::isfinite(thick))
				{
					res.ice_thickness = thick;
					res.has_thickness = 1;
				}
			}
		}
	}
	in2.close();

	if (!Cs_is_found)
	{
		if (do_warn)
			std::cerr << " WARNING: cannot find line with acceleration voltage etc in " << fn_txt << std::endl;
		return false;
	}
	if (!Final_is_found)
	{
		if (do_warn)
			std::cerr << "WARNING: cannot find line with Final values in " << fn_txt << std::endl;
		return false;
	}

	// Get rlnIceRingDensity, as suggested by Rafael Leiro from the CNIO in Madrid
	res.icering = 0.;
	std::ifstream av(fn_avrot.data(), std::ios_base::in);
	if (!av.fail())
	{
		std::string s1, s2;
		for (int i = 0; i < 5; ++i)
			std::getline(av, s1);

		std::getline(av, s1);
		tokenize(s1, words);
		int imin = -999;
		int imax = -999;
		for (int i = 0; i < (int)words.size(); i++)
		{
			if (imin < 0 && textToFloat(words[i]) >= ice_min)
			{
				imin = i;
				break;
			}
		}
		if (imin >= 0)
		{
			for (int i = imin; i < (int)words.size(); i++)
			{
				if (imax < 0 && imin > 0 && textToFloat(words[i]) > ice_max)
				{
					imax = i;
					break;
				}
			}
		}
		std::getline(av, s2);
		tokenize(s2, words);
		if (imin >= 0 && imax > imin && imax <= (int)words.size())
		{
			for (int i = imin; i < imax; i++)
				res.icering += fabs(textToFloat(words[i]));
		}
	}

	// Site 5: Extra ice stats when --use_given_ps && --extra_ice_stats (reads fn_ps_orig directly without symlink!)
	if (use_given_ps && do_extra_ice && !fn_ps_orig.empty() && exists(fn_ps_orig))
	{
		Image<RFLOAT> Ips;
		Ips.read(fn_ps_orig);
		Ips().setXmippOrigin();
		RFLOAT use_apix = (opt_angpix > 0.) ? opt_angpix : ((angpix > 0.) ? angpix : (RFLOAT)res.DStep);
		RFLOAT mysize = use_apix * XSIZE(Ips());
		RFLOAT r2ice_min  = 4 * mysize * mysize / (3.9 * 3.9);
		RFLOAT r2ice_max  = 4 * mysize * mysize / (3.5 * 3.5);
		RFLOAT r2low_min  = 4 * mysize * mysize / (4.5 * 4.5);
		RFLOAT r2low_max  = 4 * mysize * mysize / (4.0 * 4.0);
		RFLOAT r2high_min = 4 * mysize * mysize / (3.4 * 3.4);
		RFLOAT r2high_max = 4 * mysize * mysize / (3.0 * 3.0);
		RFLOAT n = 0., mean = 0., pow_band = 0., n_band = 0., M2 = 0., M4 = 0.;
		for (long int i = 0; i <= FINISHINGY(Ips()); i++)
			for (long int j = STARTINGX(Ips()); j <= FINISHINGX(Ips()); j++)
			{
				RFLOAT r2 = RFLOAT(i * i + j * j);
				if (r2 > r2ice_min && r2 < r2ice_max)
				{
					n += 1.;
					mean += A2D_ELEM(Ips(), i, j);
				}
				else if ((r2 > r2low_min && r2 < r2low_max) || (r2 > r2high_min && r2 < r2high_max))
				{
					n_band += 1.;
					pow_band += A2D_ELEM(Ips(), i, j);
				}
			}
		mean /= n;
		pow_band /= n_band;
		res.icepowerfrac = (pow_band > 0.) ? ((mean - pow_band) / pow_band) : 0.;

		for (long int i = 0; i <= FINISHINGY(Ips()); i++)
			for (long int j = STARTINGX(Ips()); j <= FINISHINGX(Ips()); j++)
			{
				RFLOAT r2 = RFLOAT(i * i + j * j);
				if (r2 > r2ice_min && r2 < r2ice_max)
				{
					RFLOAT delta = A2D_ELEM(Ips(), i, j) - mean;
					M2 += delta * delta;
					M4 += delta * delta * delta * delta;
				}
			}

		RFLOAT s2 = M2 / (n - 1);
		res.icekurtosis = (n * (n + 1) * M4) / ((n - 1) * (n - 2) * (n - 3) * (s2 * s2))
		                - (3 * (n - 1) * (n - 1)) / ((n - 2) * (n - 3));
	}
	else
	{
		res.icepowerfrac = 0.;
		res.icekurtosis  = 0.;
	}

	res.valid = 1;
	return true;
}

bool CtffindRunner::getCtffindResults(FileName fn_microot, RFLOAT &defU, RFLOAT &defV, RFLOAT &defAng, RFLOAT &CC,
		RFLOAT &HT, RFLOAT &CS, RFLOAT &AmpCnst, RFLOAT &XMAG, RFLOAT &DStep,
		RFLOAT &maxres, RFLOAT &valscore, RFLOAT &phaseshift, RFLOAT &icering, RFLOAT &icepowerfrac, RFLOAT &icekurtosis, bool do_warn)
{
	if (is_ctffind4)
	{
		return getCtffind4Results(fn_microot, defU, defV, defAng, CC, HT, CS, AmpCnst, XMAG, DStep,
		                          maxres, phaseshift, icering, icepowerfrac, icekurtosis, do_warn);
	}
	else
	{
		icering = icepowerfrac = icekurtosis = 0.;
		return getCtffind3Results(fn_microot, defU, defV, defAng, CC, HT, CS, AmpCnst, XMAG, DStep,
		                          maxres, phaseshift, valscore, do_warn);
	}
}

bool CtffindRunner::getCtffindResults(FileName fn_microot, const FileName &fn_mic_ctf_orig, RFLOAT opt_angpix, CtffindMicrographResult &res, bool do_warn)
{
	if (is_ctffind4)
	{
		return getCtffind4Results(fn_microot, fn_mic_ctf_orig, opt_angpix, res, do_warn);
	}
	else
	{
		RFLOAT defU = 0., defV = 0., defAng = 0., CC = 0., HT = 0., CS = 0., AmpCnst = 0., XMAG = 0., DStep = 0.;
		RFLOAT maxres = -999., phaseshift = -999., valscore = -999.;
		bool ok = getCtffind3Results(fn_microot, defU, defV, defAng, CC, HT, CS, AmpCnst, XMAG, DStep,
		                             maxres, phaseshift, valscore, do_warn);
		if (ok)
		{
			res.valid = 1;
			res.defU = defU; res.defV = defV; res.defAng = defAng; res.CC = CC;
			res.HT = HT; res.CS = CS; res.AmpCnst = AmpCnst; res.XMAG = XMAG; res.DStep = DStep;
			res.maxres = maxres; res.phaseshift = phaseshift; res.valscore = valscore;
			res.icering = 0.; res.icepowerfrac = 0.; res.icekurtosis = 0.;
		}
		return ok;
	}
}

bool CtffindRunner::getCtffind3Results(FileName fn_microot, RFLOAT &defU, RFLOAT &defV, RFLOAT &defAng, RFLOAT &CC,
		RFLOAT &HT, RFLOAT &CS, RFLOAT &AmpCnst, RFLOAT &XMAG, RFLOAT &DStep,
		RFLOAT &maxres, RFLOAT &phaseshift, RFLOAT &valscore, bool do_warn)
{
	FileName fn_root = getOutputFileWithNewUniqueDate(fn_microot, fn_out);
	FileName fn_log = fn_root + "_ctffind3.log";

	std::ifstream in(fn_log.data(), std::ios_base::in);
	if (in.fail())
		return false;

	in.seekg(0);

	bool Final_is_found = false;
	bool Cs_is_found = false;
	std::string line;
	std::vector<std::string> words;
	while (getline(in, line, '\n'))
	{
		if (line.find("CS[mm], HT[kV], AmpCnst, XMAG, DStep[um]") != std::string::npos ||
		    line.find("CS[mm], HT[kV], ac, XMAG, DStep[um]") != std::string::npos)
		{
			getline(in, line, '\n');
			tokenize(line, words);
			if (words.size() == 5)
			{
				Cs_is_found = true;
				CS = textToFloat(words[0]);
				HT = textToFloat(words[1]);
				AmpCnst = textToFloat(words[2]);
				XMAG = textToFloat(words[3]);
				DStep = textToFloat(words[4]);
			}
		}

		int nr_exp_cols = (do_phaseshift) ? 7 : 6;
		if (line.find("Final Values") != std::string::npos)
		{
			tokenize(line, words);
			if ((int)words.size() == nr_exp_cols)
			{
				Final_is_found = true;
				defU = textToFloat(words[0]);
				defV = textToFloat(words[1]);
				defAng = textToFloat(words[2]);
				CC = textToFloat(words[3]);
			}
		}
	}

	if (!Cs_is_found)
	{
		if (do_warn)
			std::cerr << "WARNING: cannot find line with Cs[mm], HT[kV], etc values in " << fn_log << std::endl;
		return false;
	}
	if (!Final_is_found)
	{
		if (do_warn)
			std::cerr << "WARNING: cannot find line with Final values in " << fn_log << std::endl;
		return false;
	}

	in.close();
	return Final_is_found;
}

bool CtffindRunner::getCtffind4Results(FileName fn_microot, RFLOAT &defU, RFLOAT &defV, RFLOAT &defAng, RFLOAT &CC,
		RFLOAT &HT, RFLOAT &CS, RFLOAT &AmpCnst, RFLOAT &XMAG, RFLOAT &DStep,
		RFLOAT &maxres, RFLOAT &phaseshift, RFLOAT &icering, RFLOAT &icepowerfrac, RFLOAT &icekurtosis, bool do_warn)
{
	CtffindMicrographResult res;
	initEmptyResult(res, -1);
	res.maxres = maxres;
	res.phaseshift = phaseshift;
	bool ok = getCtffind4Results(fn_microot, FileName(""), angpix, res, do_warn);
	if (ok)
	{
		defU = res.defU; defV = res.defV; defAng = res.defAng; CC = res.CC;
		HT = res.HT; CS = res.CS; AmpCnst = res.AmpCnst; XMAG = res.XMAG; DStep = res.DStep;
		maxres = res.maxres; phaseshift = res.phaseshift;
		icering = res.icering; icepowerfrac = res.icepowerfrac; icekurtosis = res.icekurtosis;
	}
	return ok;
}

bool CtffindRunner::getCtffind4Results(FileName fn_microot, const FileName &fn_mic_ctf_orig, RFLOAT opt_angpix, CtffindMicrographResult &res, bool do_warn)
{
	FileName fn_root = getOutputFileWithNewUniqueDate(fn_microot, fn_out);
	FileName fn_log  = fn_root + "_ctffind4.log";
	FileName fn_txt_fallback = fn_root + ".txt";
	FileName fn_txt_to_read = "";

	std::ifstream in(fn_log.data(), std::ios_base::in);
	if (!in.fail())
	{
		std::string line;
		std::vector<std::string> words;
		while (getline(in, line, '\n'))
		{
			if (line.find("Summary of results") != std::string::npos)
			{
				tokenize(line, words);
				if (!words.empty())
					fn_txt_to_read = words[words.size() - 1];
				break;
			}
		}
		in.close();
	}

	// Fallback to fn_root + ".txt" if log path is absent, moved, or staged path cannot be opened
	if (fn_txt_to_read.empty() || !exists(fn_txt_to_read))
	{
		if (exists(fn_txt_fallback))
			fn_txt_to_read = fn_txt_fallback;
		else
			return false;
	}

	// Resolve original power spectrum path for Site 5 (--extra_ice_stats) without requiring legacy symlinks
	FileName fn_ps = fn_mic_ctf_orig;
	if (fn_ps.empty() || !exists(fn_ps))
	{
		FileName direct_mrc = fn_microot + ".mrc";
		if (exists(direct_mrc))
			fn_ps = direct_mrc;
		else
			fn_ps = fn_root + ".mrc"; // legacy symlink fallback for --only_make_star on old jobs
	}

	FileName fn_avrot = fn_root + "_avrot.txt";
	return parseCtffind4Files(fn_txt_to_read, fn_avrot, fn_ps, opt_angpix, res, do_warn);
}
