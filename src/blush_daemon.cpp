// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#include "src/blush_daemon.h"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <limits.h>
#include <locale>
#include <regex>
#include <signal.h>
#include <spawn.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern char **environ;

namespace {

std::atomic<unsigned long long> g_shm_seq(0);

std::string jsonEscape(const std::string &s)
{
	std::string out;
	out.reserve(s.size() + 8);
	for (unsigned char c : s)
	{
		switch (c)
		{
		case '"':  out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\b': out += "\\b"; break;
		case '\f': out += "\\f"; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		default:
			if (c < 0x20)
			{
				char buf[8];
				std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
				out += buf;
			}
			else
			{
				out.push_back((char)c);
			}
			break;
		}
	}
	return out;
}

std::vector<std::string> splitShellArgs(const std::string &s)
{
	std::vector<std::string> tokens;
	std::string cur;
	bool in_single = false, in_double = false, escaped = false;
	for (size_t i = 0; i < s.size(); i++)
	{
		char c = s[i];
		if (escaped)
		{
			cur.push_back(c);
			escaped = false;
		}
		else if (c == '\\' && !in_single)
		{
			escaped = true;
		}
		else if (c == '\'' && !in_double)
		{
			in_single = !in_single;
		}
		else if (c == '"' && !in_single)
		{
			in_double = !in_double;
		}
		else if ((c == ' ' || c == '\t' || c == '\n' || c == '\r') && !in_single && !in_double)
		{
			if (!cur.empty())
			{
				tokens.push_back(cur);
				cur.clear();
			}
		}
		else
		{
			cur.push_back(c);
		}
	}
	if (!cur.empty())
		tokens.push_back(cur);
	return tokens;
}

std::string findBlushExecutable()
{
#ifdef __linux__
	char exe_path[PATH_MAX];
	ssize_t n = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
	if (n > 0)
	{
		exe_path[n] = '\0';
		std::string dir(exe_path);
		size_t slash = dir.find_last_of('/');
		if (slash != std::string::npos)
		{
			std::string candidate = dir.substr(0, slash + 1) + "relion_python_blush";
			if (access(candidate.c_str(), X_OK) == 0)
				return candidate;
		}
	}
#endif
	return "relion_python_blush";
}

std::string getCurrentWorkingDir()
{
	char cwd[PATH_MAX];
	if (getcwd(cwd, sizeof(cwd)) != NULL)
		return std::string(cwd);
	return ".";
}

bool envFlagTrue(const char *name)
{
	const char *v = std::getenv(name);
	if (v == NULL) return false;
	return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0);
}

bool hasShmSpace(const std::string &dir, uint64_t required_bytes)
{
	struct statvfs st;
	if (statvfs(dir.c_str(), &st) != 0)
		return false;
	const uint64_t avail = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
	return avail > required_bytes;
}

bool writeFloatBinaryFile(const std::string &path, const float *buf, size_t count)
{
	int fd = open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0600);
	if (fd < 0)
		return false;
	const unsigned char *p = reinterpret_cast<const unsigned char*>(buf);
	size_t remaining = count * sizeof(float);
	while (remaining > 0)
	{
		ssize_t n = write(fd, p, remaining);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			close(fd);
			unlink(path.c_str());
			return false;
		}
		p += (size_t)n;
		remaining -= (size_t)n;
	}
	if (close(fd) != 0)
	{
		unlink(path.c_str());
		return false;
	}
	return true;
}

bool readFloatBinaryFile(const std::string &path, float *buf, size_t count)
{
	FILE *fp = std::fopen(path.c_str(), "rb");
	if (fp == NULL)
		return false;
	const size_t nread = std::fread(buf, sizeof(float), count, fp);
	std::fclose(fp);
	return (nread == count);
}

bool responseIsOk(const std::string &resp_line, std::string &err_out)
{
	if (resp_line.find("\"status\":\"error\"") != std::string::npos ||
	    resp_line.find("\"status\": \"error\"") != std::string::npos)
	{
		err_out = resp_line;
		return false;
	}
	if (resp_line.find("{\"status\":\"ok\"") == 0 ||
	    resp_line.find("{\"status\": \"ok\"") == 0 ||
	    resp_line.find("\"status\":\"ok\"") != std::string::npos ||
	    resp_line.find("\"status\": \"ok\"") != std::string::npos)
		return true;
	err_out = resp_line.empty() ? "Empty response from Blush daemon" : resp_line;
	return false;
}

bool preallocateFile(const std::string &path, size_t bytes)
{
	int fd = open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
	if (fd < 0)
		return false;
	bool ok = false;
#if defined(__linux__)
	if (posix_fallocate(fd, 0, (off_t)bytes) == 0)
		ok = true;
	else
#endif
	if (ftruncate(fd, (off_t)bytes) == 0)
		ok = true;
	close(fd);
	if (!ok)
		unlink(path.c_str());
	return ok;
}

// Async-signal-safe registry of active /dev/shm temp files so SIGTERM/SIGINT does not leak blobs.
static const int kMaxActiveShmSlots = 32;
static char g_active_shm_paths[kMaxActiveShmSlots][PATH_MAX];
static std::atomic<int> g_active_shm_state[kMaxActiveShmSlots]; // 0=free, 1=writing, 2=active
static_assert(std::atomic<int>::is_always_lock_free, "atomic<int> must be lock-free for signal safety");
static std::atomic<bool> g_blush_sig_installed{false};
static struct sigaction g_blush_prev_sigterm;
static struct sigaction g_blush_prev_sigint;
static std::atomic<bool> g_blush_has_prev_sigterm{false};
static std::atomic<bool> g_blush_has_prev_sigint{false};

void blushShmSignalHandler(int sig)
{
	for (int i = 0; i < kMaxActiveShmSlots; i++)
	{
		if (g_active_shm_state[i].load(std::memory_order_acquire) == 2 && g_active_shm_paths[i][0] != '\0')
			unlink(g_active_shm_paths[i]);
	}
	const struct sigaction *prev = NULL;
	if (sig == SIGTERM && g_blush_has_prev_sigterm.load(std::memory_order_acquire))
		prev = &g_blush_prev_sigterm;
	else if (sig == SIGINT && g_blush_has_prev_sigint.load(std::memory_order_acquire))
		prev = &g_blush_prev_sigint;

	if (prev != NULL && !(!(prev->sa_flags & SA_SIGINFO) && prev->sa_handler == blushShmSignalHandler))
		sigaction(sig, prev, NULL);
	else
		std::signal(sig, SIG_DFL);
	raise(sig);
}

void installBlushShmSignalHandlers()
{
	if (!g_blush_sig_installed.exchange(true, std::memory_order_acq_rel))
	{
		auto installOne = [](int sig, struct sigaction &prev_out, std::atomic<bool> &has_prev) {
			struct sigaction prev;
			std::memset(&prev, 0, sizeof(prev));
			if (sigaction(sig, NULL, &prev) == 0)
			{
				if (!(prev.sa_flags & SA_SIGINFO) && prev.sa_handler == SIG_IGN)
					return; // Preserve SIG_IGN (e.g. nohup)
				prev_out = prev;
				has_prev.store(true, std::memory_order_release);
			}
			struct sigaction sa;
			std::memset(&sa, 0, sizeof(sa));
			sa.sa_handler = blushShmSignalHandler;
			sigemptyset(&sa.sa_mask);
			sa.sa_flags = SA_RESETHAND;
			sigaction(sig, &sa, NULL);
		};
		installOne(SIGTERM, g_blush_prev_sigterm, g_blush_has_prev_sigterm);
		installOne(SIGINT, g_blush_prev_sigint, g_blush_has_prev_sigint);
	}
}

struct ShmFileCleanupGuard
{
	std::vector<std::string> paths;
	std::vector<int> slots;

	void registerPath(const std::string &p)
	{
		if (p.empty()) return;
		paths.push_back(p);
		installBlushShmSignalHandlers();
		if (p.size() < PATH_MAX)
		{
			for (int i = 0; i < kMaxActiveShmSlots; i++)
			{
				int expected = 0;
				if (g_active_shm_state[i].compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
				{
					std::memcpy(g_active_shm_paths[i], p.c_str(), p.size() + 1);
					g_active_shm_state[i].store(2, std::memory_order_release);
					slots.push_back(i);
					break;
				}
			}
		}
	}

	void clearAll()
	{
		// Unlink files before releasing signal-handler slots so SIGTERM cannot leak paths in between.
		for (size_t i = 0; i < paths.size(); i++)
		{
			if (!paths[i].empty())
				unlink(paths[i].c_str());
		}
		paths.clear();
		for (size_t i = 0; i < slots.size(); i++)
		{
			int idx = slots[i];
			g_active_shm_state[idx].store(0, std::memory_order_release);
		}
		slots.clear();
	}

	~ShmFileCleanupGuard() { clearAll(); }
};

} // anonymous namespace

BlushDaemonClient& BlushDaemonClient::instance()
{
	static BlushDaemonClient inst;
	return inst;
}

BlushDaemonClient::BlushDaemonClient()
	: active(false), is_owner(false), child_pid(-1), num_workers(1)
{}

BlushDaemonClient::~BlushDaemonClient()
{
	shutdown();
}

bool BlushDaemonClient::startLocal(const std::string &blush_args, int verb)
{
	if (active)
		return true;
	if (envFlagTrue("RELION_BLUSH_NO_DAEMON"))
		return false;

	// Choose /dev/shm if writable, else /tmp (socket path strictly < 108 chars)
	std::string base_dir = "/dev/shm";
	if (access(base_dir.c_str(), W_OK | X_OK) != 0)
		base_dir = "/tmp";

	std::ostringstream oss;
	oss << base_dir << "/rblush_" << (unsigned long)getuid() << "_" << (unsigned long)getpid() << ".sock";
	std::string candidate_sock = oss.str();
	if (candidate_sock.size() >= sizeof(((struct sockaddr_un*)0)->sun_path))
		return false;

	unlink(candidate_sock.c_str());

	std::string exe = findBlushExecutable();
	std::vector<std::string> argv_str;
	argv_str.push_back(exe);
	argv_str.push_back("--daemon");
	argv_str.push_back("--socket");
	argv_str.push_back(candidate_sock);
	argv_str.push_back("--parent-pid");
	argv_str.push_back(std::to_string((long long)getpid()));

	std::vector<std::string> extra = splitShellArgs(blush_args);
	for (size_t i = 0; i < extra.size(); i++)
		argv_str.push_back(extra[i]);

	std::vector<char*> argv_c;
	argv_c.reserve(argv_str.size() + 1);
	for (size_t i = 0; i < argv_str.size(); i++)
		argv_c.push_back(const_cast<char*>(argv_str[i].c_str()));
	argv_c.push_back(NULL);

	// Use posix_spawnp (CLONE_VM | CLONE_VFORK on modern glibc) to avoid unsafe COW fork()
	// over active CUDA/MPI/RDMA contexts, and close all inherited FDs >= 3.
	posix_spawn_file_actions_t actions;
	if (posix_spawn_file_actions_init(&actions) != 0)
		return false;
	posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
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

	pid_t pid = -1;
	int spawn_rc = posix_spawnp(&pid, exe.c_str(), &actions, NULL, argv_c.data(), environ);
	posix_spawn_file_actions_destroy(&actions);
	if (spawn_rc != 0 || pid <= 0)
		return false;

	// Parent: poll until daemon binds socket and answers ping (or exits prematurely)
	sock_path = candidate_sock;
	child_pid = pid;
	is_owner = true;

	const int max_polls = 1200; // up to 60s (allows model download/compile warmup)
	bool ready = false;
	for (int i = 0; i < max_polls; i++)
	{
		int status = 0;
		pid_t w = waitpid(child_pid, &status, WNOHANG);
		if (w == child_pid)
		{
			child_pid = -1;
			break;
		}
		if (access(sock_path.c_str(), F_OK) == 0 && ping())
		{
			ready = true;
			break;
		}
		usleep(50000); // 50 ms
	}

	if (!ready)
	{
		if (verb > 0)
			std::cerr << " WARNING: Persistent Blush daemon failed to start; falling back to per-iteration Blush invocation." << std::endl;
		shutdown();
		return false;
	}

	active = true;
	if (verb > 0)
		std::cout << " + Started persistent Blush daemon (" << sock_path << ")" << std::endl;
	return true;
}

bool BlushDaemonClient::attach(const std::string &path)
{
	if (path.empty())
		return false;
	if (active && is_owner)
		return true;
	sock_path = path;
	is_owner = false;
	child_pid = -1;
	active = ping();
	return active;
}

void BlushDaemonClient::shutdown()
{
	if (is_owner)
	{
		if (active && !sock_path.empty())
		{
			std::string resp, err;
			sendRequest("{\"cmd\":\"shutdown\"}\n", resp, err);
		}
		if (child_pid > 0)
		{
			// Wait up to 5s for graceful exit, then SIGTERM
			bool exited = false;
			for (int i = 0; i < 100; i++)
			{
				int status = 0;
				if (waitpid(child_pid, &status, WNOHANG) == child_pid)
				{
					exited = true;
					break;
				}
				usleep(50000);
			}
			if (!exited)
			{
				kill(child_pid, SIGTERM);
				// Poll up to 2.5s for SIGTERM exit before escalating to SIGKILL (prevents permanent hang)
				for (int i = 0; i < 50; i++)
				{
					int status = 0;
					if (waitpid(child_pid, &status, WNOHANG) == child_pid)
					{
						exited = true;
						break;
					}
					usleep(50000);
				}
			}
			if (!exited)
			{
				kill(child_pid, SIGKILL);
				int status = 0;
				waitpid(child_pid, &status, 0);
			}
			child_pid = -1;
		}
		if (!sock_path.empty())
			unlink(sock_path.c_str());
	}
	active = false;
	is_owner = false;
	sock_path.clear();
}

bool BlushDaemonClient::sendRequest(const std::string &json_line, std::string &resp_line, std::string &err_out)
{
	resp_line.clear();
	if (sock_path.empty() || sock_path.size() >= sizeof(((struct sockaddr_un*)0)->sun_path))
	{
		err_out = "Invalid Blush daemon socket path";
		return false;
	}

	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
	{
		err_out = std::string("socket() failed: ") + std::strerror(errno);
		return false;
	}

	struct sockaddr_un addr;
	std::memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);

	if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0)
	{
		err_out = std::string("connect() failed: ") + std::strerror(errno);
		close(fd);
		return false;
	}

	size_t sent = 0;
	while (sent < json_line.size())
	{
		ssize_t n = send(fd, json_line.data() + sent, json_line.size() - sent, MSG_NOSIGNAL);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			err_out = std::string("send() failed: ") + std::strerror(errno);
			close(fd);
			return false;
		}
		sent += (size_t)n;
	}

	char buf[4096];
	while (true)
	{
		ssize_t n = recv(fd, buf, sizeof(buf), 0);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			err_out = std::string("recv() failed: ") + std::strerror(errno);
			close(fd);
			return false;
		}
		if (n == 0)
			break;
		resp_line.append(buf, (size_t)n);
		if (resp_line.find('\n') != std::string::npos)
			break;
	}
	close(fd);
	return true;
}

bool BlushDaemonClient::ping()
{
	std::string resp, err;
	if (!sendRequest("{\"cmd\":\"ping\"}\n", resp, err))
		return false;
	if (!responseIsOk(resp, err))
		return false;
	num_workers = 1;
	const size_t pos = resp.find("\"num_workers\"");
	if (pos != std::string::npos)
	{
		const size_t colon = resp.find(':', pos);
		if (colon != std::string::npos)
		{
			char *endp = NULL;
			long v = std::strtol(resp.c_str() + colon + 1, &endp, 10);
			if (endp != resp.c_str() + colon + 1 && v >= 1 && v <= 64)
				num_workers = (int)v;
		}
	}
	return true;
}

bool BlushDaemonClient::runStarFile(const std::string &star_file, const std::string &blush_args, std::string &err_out)
{
	if (!active)
		return false;
	std::ostringstream oss;
	oss << "{\"cmd\":\"run\""
	    << ",\"star_file\":\"" << jsonEscape(star_file) << "\""
	    << ",\"cwd\":\"" << jsonEscape(getCurrentWorkingDir()) << "\""
	    << ",\"args\":\"" << jsonEscape(blush_args) << "\"}\n";

	std::string resp;
	if (!sendRequest(oss.str(), resp, err_out))
		return false;
	return responseIsOk(resp, err_out);
}

bool BlushDaemonClient::runStarFileWithShmOut(
		const std::string &star_file,
		const std::string &blush_args,
		int ori_size,
		int ref_dim,
		MultidimArray<RFLOAT> &vol_out,
		bool &used_shm_out,
		std::string &err_out)
{
	used_shm_out = false;
	if (!active)
		return false;

	const std::string shm_dir = "/dev/shm";
	std::string p_out;
	size_t out_elems = 0;
	ShmFileCleanupGuard cleanup;

	if (ref_dim == 3 && ori_size > 0 && !envFlagTrue("RELION_BLUSH_KEEP_FILES")
	    && access(shm_dir.c_str(), W_OK | X_OK) == 0)
	{
		out_elems = (size_t)ori_size * (size_t)ori_size * (size_t)ori_size;
		const size_t out_bytes = out_elems * sizeof(float);
		if (hasShmSpace(shm_dir, (uint64_t)out_bytes + (64ULL << 20)))
		{
			static std::atomic<unsigned long long> star_seq(0);
			const unsigned long long id = star_seq.fetch_add(1, std::memory_order_relaxed);
			std::ostringstream prefix;
			prefix << shm_dir << "/rblush_so_" << (unsigned long)getuid() << "_" << (long)getpid() << "_" << id << ".bin";
			p_out = prefix.str();
			cleanup.registerPath(p_out);
			if (!preallocateFile(p_out, out_bytes))
			{
				cleanup.clearAll();
				p_out.clear();
			}
		}
	}

	std::ostringstream oss;
	oss.imbue(std::locale::classic());
	oss << "{\"cmd\":\"run\""
	    << ",\"star_file\":\"" << jsonEscape(star_file) << "\""
	    << ",\"cwd\":\"" << jsonEscape(getCurrentWorkingDir()) << "\""
	    << ",\"args\":\"" << jsonEscape(blush_args) << "\"";
	if (!p_out.empty())
		oss << ",\"shm_out_path\":\"" << jsonEscape(p_out) << "\"";
	oss << "}\n";

	std::string resp;
	if (!sendRequest(oss.str(), resp, err_out))
		return false;
	if (!responseIsOk(resp, err_out))
		return false;

	if (!p_out.empty())
	{
		std::vector<float> buf_out(out_elems);
		if (!readFloatBinaryFile(p_out, buf_out.data(), out_elems))
		{
			err_out = "Failed reading Blush SHM output volume from " + p_out;
			return false;
		}
		vol_out.resize(ori_size, ori_size, ori_size);
		RFLOAT *dst = MULTIDIM_ARRAY(vol_out);
		const bool use_omp_out = (out_elems > 262144)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) if(use_omp_out)
		for (size_t n = 0; n < out_elems; n++)
			dst[n] = (RFLOAT)buf_out[n];
		vol_out.setXmippOrigin();
		used_shm_out = true;
	}

	return true;
}

bool BlushDaemonClient::runCompactShm(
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
		std::string &err_out)
{
	fatal_err = false;
	if (!active || ref_dim != 3)
		return false;
	if (ori_size <= 0 || (ori_size % 2) != 0 || r_max < 0 || !data.sameShape(weight) || STARTINGX(data) != 0)
		return false;
	if (envFlagTrue("RELION_BLUSH_KEEP_FILES"))
		return false;

	const std::string shm_dir = "/dev/shm";
	if (access(shm_dir.c_str(), W_OK | X_OK) != 0)
		return false;

	const int padoridim = ROUND(padding_factor * ori_size);
	if (padoridim <= 0 || (padoridim % 2) != 0)
		return false;
	const int r_max_pad = ROUND(padding_factor * r_max);
	const long int max_r2 = (long int)r_max_pad * (long int)r_max_pad;
	const int compact_dim = std::max(2, std::min(2 * (r_max_pad + 1), padoridim));
	const int cx = compact_dim / 2 + 1;
	const size_t compact_elems = (size_t)compact_dim * (size_t)compact_dim * (size_t)cx;
	const size_t compact_bytes = compact_elems * sizeof(float);
	const size_t out_elems = (size_t)ori_size * (size_t)ori_size * (size_t)ori_size;
	const size_t out_bytes = out_elems * sizeof(float);

	// Require 3x compact_bytes + out_bytes + 256 MiB headroom in /dev/shm
	// (inputs are unlinked immediately after Blush loads them into RAM/GPU)
	const uint64_t required_shm = 3ULL * (uint64_t)compact_bytes + (uint64_t)out_bytes + (256ULL << 20);
	if (!hasShmSpace(shm_dir, required_shm))
		return false;

	// Extract compact float32 real, imag, weight directly from centered BackProjector arrays
	// Matches Projector::decenter(..., max_r2) + windowFourierTransform(..., padoridim) identically.
	std::vector<float> buf_real(compact_elems, 0.0f);
	std::vector<float> buf_imag(compact_elems, 0.0f);
	std::vector<float> buf_weight(compact_elems, 0.0f);

	const long int dz0 = STARTINGZ(data), dz1 = FINISHINGZ(data);
	const long int dy0 = STARTINGY(data), dy1 = FINISHINGY(data);
	const long int dx1 = FINISHINGX(data);
	const bool use_omp = (compact_elems > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = 0; k < compact_dim; k++)
	{
		const long int kp = (k < cx) ? k : (k - compact_dim);
		const long int kp2 = kp * kp;
		if (kp2 > max_r2 || kp < dz0 || kp > dz1)
			continue;
		const size_t k_off = (size_t)k * (size_t)compact_dim * (size_t)cx;
		for (long int i = 0; i < compact_dim; i++)
		{
			const long int ip = (i < cx) ? i : (i - compact_dim);
			const long int rem = max_r2 - kp2 - ip * ip;
			if (rem < 0 || ip < dy0 || ip > dy1)
				continue;
			const size_t row_off = k_off + (size_t)i * (size_t)cx;
			const Complex *d_row = &A3D_ELEM(data, kp, ip, 0);
			const RFLOAT *w_row = &A3D_ELEM(weight, kp, ip, 0);
			for (long int j = 0; j < cx && j <= dx1 && j * j <= rem; j++)
			{
				buf_real[row_off + (size_t)j] = (float)d_row[j].real;
				buf_imag[row_off + (size_t)j] = (float)d_row[j].imag;
				buf_weight[row_off + (size_t)j] = (float)w_row[j];
			}
		}
	}

	const unsigned long long seq = g_shm_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream prefix;
	prefix << shm_dir << "/rblush_" << (unsigned long)getuid() << "_" << (unsigned long)getpid() << "_" << seq;
	const std::string p_real = prefix.str() + "_r.bin";
	const std::string p_imag = prefix.str() + "_i.bin";
	const std::string p_weight = prefix.str() + "_w.bin";
	const std::string p_out = prefix.str() + "_o.bin";

	ShmFileCleanupGuard cleanup;
	cleanup.registerPath(p_real);
	cleanup.registerPath(p_imag);
	cleanup.registerPath(p_weight);
	cleanup.registerPath(p_out);

	if (!writeFloatBinaryFile(p_real, buf_real.data(), compact_elems) ||
	    !writeFloatBinaryFile(p_imag, buf_imag.data(), compact_elems) ||
	    !writeFloatBinaryFile(p_weight, buf_weight.data(), compact_elems) ||
	    !preallocateFile(p_out, out_bytes))
	{
		return false; // Fall back cleanly to standard disk path (prevents ENOSPC TOCTOU)
	}
	// Release host staging memory before daemon GPU/CPU work
	std::vector<float>().swap(buf_real);
	std::vector<float>().swap(buf_imag);
	std::vector<float>().swap(buf_weight);

	// Replicate exact mode / volume_id / half detection from relion_blush/util.py:load_input_data
	const std::string fn_star_equiv = std::string(fn_out) + "_external_reconstruct.star";
	const std::string fn_recons = std::string(fn_out) + "_external_reconstruct.mrc";
	const std::string log_path = fn_recons.substr(0, fn_recons.size() - 4) + ".log";

	int volume_id = 1;
	{
		std::smatch m;
		if (std::regex_search(fn_star_equiv, m, std::regex("class([0-9]{3})")))
			volume_id = std::max(std::stoi(m[1].str()), 0);
		else if (std::regex_search(fn_star_equiv, m, std::regex("body([0-9]{3})")))
			volume_id = std::max(std::stoi(m[1].str()), 0);
	}

	bool doing_half_maps = false;
	int this_half_index = 0;
	int other_half_index = 0;
	if (fn_star_equiv.find("half1") != std::string::npos)
	{
		doing_half_maps = true;
		this_half_index = 1;
		other_half_index = 2;
	}
	else if (fn_star_equiv.find("half2") != std::string::npos)
	{
		doing_half_maps = true;
		this_half_index = 2;
		other_half_index = 1;
	}

	bool any_fsc = false;
	const long int n_spec = XSIZE(tau2);
	for (long int ii = 0; ii < n_spec && ii < XSIZE(fsc_halves); ii++)
	{
		const RFLOAT fv = DIRECT_A1D_ELEM(fsc_halves, ii);
		if (std::isfinite(fv) && fv != 0.)
		{
			any_fsc = true;
			break;
		}
	}

	std::string mode;
	if (doing_half_maps)
		mode = "refine";
	else if (any_fsc)
		mode = "refine_final";
	else
		mode = "classification";

	std::ostringstream req;
	req.imbue(std::locale::classic());
	req << std::setprecision(15);
	const double safe_pad = std::isfinite((double)padding_factor) ? (double)padding_factor : 2.0;
	const double safe_px  = std::isfinite((double)pixel_size) ? (double)pixel_size : 1.0;
	const double safe_dia = std::isfinite((double)particle_diameter) ? (double)particle_diameter : 0.0;
	const double safe_fud = std::isfinite((double)tau2_fudge) ? (double)tau2_fudge : 1.0;
	req << "{\"cmd\":\"run\""
	    << ",\"cwd\":\"" << jsonEscape(getCurrentWorkingDir()) << "\""
	    << ",\"args\":\"" << jsonEscape(blush_args) << "\""
	    << ",\"shm_meta\":{"
	    << "\"real_path\":\"" << jsonEscape(p_real) << "\""
	    << ",\"imag_path\":\"" << jsonEscape(p_imag) << "\""
	    << ",\"weight_path\":\"" << jsonEscape(p_weight) << "\""
	    << ",\"out_path\":\"" << jsonEscape(p_out) << "\""
	    << ",\"compact_dim\":" << compact_dim
	    << ",\"padded_dim\":" << padoridim
	    << ",\"original_size\":" << ori_size
	    << ",\"current_size\":" << (2 * r_max)
	    << ",\"padding\":" << safe_pad
	    << ",\"pixel_size\":" << safe_px
	    << ",\"particle_diameter\":" << safe_dia
	    << ",\"fudge\":" << safe_fud
	    << ",\"output_path\":\"" << jsonEscape(fn_recons) << "\""
	    << ",\"log_path\":\"" << jsonEscape(log_path) << "\""
	    << ",\"volume_id\":" << volume_id
	    << ",\"doing_half_maps\":" << (doing_half_maps ? "true" : "false")
	    << ",\"this_half_index\":" << (doing_half_maps ? std::to_string(this_half_index) : "null")
	    << ",\"other_half_index\":" << (doing_half_maps ? std::to_string(other_half_index) : "null")
	    << ",\"mode\":\"" << mode << "\""
	    << ",\"keep_files\":false"
	    << ",\"unlink_inputs\":true"
	    << ",\"tau2_spectra\":[";
	for (long int ii = 0; ii < n_spec; ii++)
	{
		if (ii > 0) req << ",";
		const RFLOAT tv = DIRECT_A1D_ELEM(tau2, ii);
		req << (std::isfinite(tv) ? tv : (RFLOAT)0.);
	}
	req << "],\"fsc_spectra\":[";
	for (long int ii = 0; ii < n_spec; ii++)
	{
		if (ii > 0) req << ",";
		const RFLOAT fv = (ii < XSIZE(fsc_halves)) ? DIRECT_A1D_ELEM(fsc_halves, ii) : (RFLOAT)0.;
		req << (std::isfinite(fv) ? fv : (RFLOAT)0.);
	}
	req << "]}}\n";

	std::string resp;
	if (!sendRequest(req.str(), resp, err_out))
	{
		fatal_err = true;
		return false;
	}
	if (!responseIsOk(resp, err_out))
	{
		fatal_err = true;
		return false;
	}

	std::vector<float> buf_out(out_elems);
	if (!readFloatBinaryFile(p_out, buf_out.data(), out_elems))
	{
		fatal_err = true;
		err_out = "Failed reading Blush output volume from " + p_out;
		return false;
	}

	vol_out.resize(ori_size, ori_size, ori_size);
	RFLOAT *dst = MULTIDIM_ARRAY(vol_out);
	const bool use_omp_out = (out_elems > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) if(use_omp_out)
	for (size_t n = 0; n < out_elems; n++)
		dst[n] = (RFLOAT)buf_out[n];
	vol_out.setXmippOrigin();

	return true;
}
