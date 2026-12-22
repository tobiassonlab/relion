// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#include "src/topaz_daemon.h"
#include "src/metadata_table.h"

#include <algorithm>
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
#include <mutex>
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

extern char **environ;

namespace {

std::atomic<unsigned long long> g_topaz_seq(0);
std::mutex g_registry_mu;
std::vector<TopazDaemonClient*> g_active_clients;

void registerClient(TopazDaemonClient *c)
{
	std::lock_guard<std::mutex> lk(g_registry_mu);
	if (std::find(g_active_clients.begin(), g_active_clients.end(), c) == g_active_clients.end())
		g_active_clients.push_back(c);
}

void unregisterClient(TopazDaemonClient *c)
{
	std::lock_guard<std::mutex> lk(g_registry_mu);
	auto it = std::find(g_active_clients.begin(), g_active_clients.end(), c);
	if (it != g_active_clients.end())
		g_active_clients.erase(it);
}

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

std::string resolveTopazExecutable(const std::string &requested)
{
	std::string exe = requested.empty() ? std::string("relion_python_topaz") : requested;
	if (exe.find('/') != std::string::npos)
		return exe;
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
			std::string candidate = dir.substr(0, slash + 1) + exe;
			if (access(candidate.c_str(), X_OK) == 0)
				return candidate;
		}
	}
#endif
	return exe;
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
	const int rc = close(fd);
	if (rc != 0)
	{
		unlink(path.c_str());
		return false;
	}
	return true;
}

bool responseIsOk(const std::string &resp_line, std::string &err_out)
{
	if (resp_line.find("\"status\":\"error\"") != std::string::npos ||
	    resp_line.find("\"status\": \"error\"") != std::string::npos)
	{
		err_out = resp_line;
		return false;
	}
	if (resp_line.find("\"status\":\"ok\"") != std::string::npos ||
	    resp_line.find("\"status\": \"ok\"") != std::string::npos)
		return true;
	err_out = resp_line.empty() ? "Empty response from Topaz daemon" : resp_line;
	return false;
}

bool extractJsonIntField(const std::string &json, const std::string &key, long long &val_out)
{
	std::string pat = "\"" + key + "\"";
	size_t pos = json.find(pat);
	if (pos == std::string::npos)
		return false;
	pos = json.find(':', pos + pat.size());
	if (pos == std::string::npos)
		return false;
	pos++;
	while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t'))
		pos++;
	char *endp = NULL;
	val_out = std::strtoll(json.c_str() + pos, &endp, 10);
	return (endp != NULL && endp != json.c_str() + pos);
}

// Async-signal-safe registry of active Topaz /dev/shm temp files for SIGTERM/SIGINT cleanup.
static const int kMaxTopazShmSlots = 16;
static char g_topaz_shm_paths[kMaxTopazShmSlots][PATH_MAX];
static std::atomic<int> g_topaz_shm_state[kMaxTopazShmSlots]; // 0=free, 1=writing, 2=active
static_assert(std::atomic<int>::is_always_lock_free, "atomic<int> must be lock-free for signal safety");
static std::atomic<bool> g_topaz_sig_installed{false};
static struct sigaction g_topaz_prev_sigterm;
static struct sigaction g_topaz_prev_sigint;
static std::atomic<bool> g_topaz_has_prev_sigterm{false};
static std::atomic<bool> g_topaz_has_prev_sigint{false};

void topazShmSignalHandler(int sig)
{
	for (int i = 0; i < kMaxTopazShmSlots; i++)
	{
		if (g_topaz_shm_state[i].load(std::memory_order_acquire) == 2 && g_topaz_shm_paths[i][0] != '\0')
			unlink(g_topaz_shm_paths[i]);
	}
	const struct sigaction *prev = NULL;
	if (sig == SIGTERM && g_topaz_has_prev_sigterm.load(std::memory_order_acquire))
		prev = &g_topaz_prev_sigterm;
	else if (sig == SIGINT && g_topaz_has_prev_sigint.load(std::memory_order_acquire))
		prev = &g_topaz_prev_sigint;

	if (prev != NULL && !(!(prev->sa_flags & SA_SIGINFO) && prev->sa_handler == topazShmSignalHandler))
		sigaction(sig, prev, NULL);
	else
		std::signal(sig, SIG_DFL);
	raise(sig);
}

void installTopazShmSignalHandlers()
{
	if (!g_topaz_sig_installed.exchange(true, std::memory_order_acq_rel))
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
			sa.sa_handler = topazShmSignalHandler;
			sigemptyset(&sa.sa_mask);
			sa.sa_flags = SA_RESETHAND;
			sigaction(sig, &sa, NULL);
		};
		installOne(SIGTERM, g_topaz_prev_sigterm, g_topaz_has_prev_sigterm);
		installOne(SIGINT, g_topaz_prev_sigint, g_topaz_has_prev_sigint);
	}
}

struct ShmFileCleanupGuard
{
	std::string path;
	int slot = -1;
	explicit ShmFileCleanupGuard(const std::string &p) : path(p)
	{
		if (!path.empty())
		{
			installTopazShmSignalHandlers();
			if (path.size() < PATH_MAX)
			{
				for (int i = 0; i < kMaxTopazShmSlots; i++)
				{
					int expected = 0;
					if (g_topaz_shm_state[i].compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
					{
						std::memcpy(g_topaz_shm_paths[i], path.c_str(), path.size() + 1);
						g_topaz_shm_state[i].store(2, std::memory_order_release);
						slot = i;
						break;
					}
				}
			}
		}
	}
	~ShmFileCleanupGuard()
	{
		// Unlink file before releasing signal-handler slot so SIGTERM cannot leak path in between.
		if (!path.empty())
			unlink(path.c_str());
		if (slot >= 0)
		{
			g_topaz_shm_state[slot].store(0, std::memory_order_release);
			slot = -1;
		}
	}
};

} // anonymous namespace

bool TopazDaemonClient::envFlagTrue(const char *name)
{
	const char *v = std::getenv(name);
	if (v == NULL) return false;
	return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
	        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0);
}

bool TopazDaemonClient::hasShmSpace(const std::string &dir, uint64_t required_bytes)
{
	struct statvfs st;
	if (statvfs(dir.c_str(), &st) != 0)
		return false;
	const uint64_t avail = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
	return avail > required_bytes;
}

TopazDaemonClient::TopazDaemonClient()
	: active(false), child_pid(-1), dev_id(-1)
{}

TopazDaemonClient::~TopazDaemonClient()
{
	shutdown();
}

void TopazDaemonClient::shutdownAll()
{
	std::vector<TopazDaemonClient*> snapshot;
	{
		std::lock_guard<std::mutex> lk(g_registry_mu);
		snapshot = g_active_clients;
	}
	for (size_t i = 0; i < snapshot.size(); i++)
	{
		if (snapshot[i] != NULL)
			snapshot[i]->shutdown();
	}
}

bool TopazDaemonClient::start(
		const std::string &topaz_exe,
		int device_id,
		const std::string &model_name,
		const std::string &extra_args,
		int num_threads,
		int ranks_on_gpu,
		int verb)
{
	if (active)
		return true;
	if (envFlagTrue("RELION_TOPAZ_NO_DAEMON"))
		return false;

	// Choose /dev/shm if writable, else /tmp (socket path strictly < 108 chars)
	std::string base_dir = "/dev/shm";
	if (access(base_dir.c_str(), W_OK | X_OK) != 0)
		base_dir = "/tmp";

	const unsigned long long seq = g_topaz_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream oss;
	if (device_id >= 0)
		oss << base_dir << "/rtopaz_" << (unsigned long)getuid() << "_" << (unsigned long)getpid()
		    << "_g" << device_id << "_" << seq << ".sock";
	else
		oss << base_dir << "/rtopaz_" << (unsigned long)getuid() << "_" << (unsigned long)getpid()
		    << "_cpu_" << seq << ".sock";

	std::string candidate_sock = oss.str();
	if (candidate_sock.size() >= sizeof(((struct sockaddr_un*)0)->sun_path))
		return false;

	unlink(candidate_sock.c_str());

	std::string exe = resolveTopazExecutable(topaz_exe);
	std::vector<std::string> argv_str;
	argv_str.push_back(exe);
	argv_str.push_back("--daemon");
	argv_str.push_back("--socket");
	argv_str.push_back(candidate_sock);
	argv_str.push_back("--parent-pid");
	argv_str.push_back(std::to_string((long long)getpid()));
	argv_str.push_back("-d");
	argv_str.push_back(std::to_string(device_id));
	if (!model_name.empty())
	{
		argv_str.push_back("-m");
		argv_str.push_back(model_name);
	}
	if (num_threads != 0)
	{
		argv_str.push_back("-j");
		argv_str.push_back(std::to_string(num_threads));
	}
	if (ranks_on_gpu > 1)
	{
		argv_str.push_back("--ranks-on-gpu");
		argv_str.push_back(std::to_string(ranks_on_gpu));
	}
	if (!extra_args.empty())
	{
		argv_str.push_back("--extra-args");
		argv_str.push_back(extra_args);
	}

	std::vector<char*> argv_c;
	argv_c.reserve(argv_str.size() + 1);
	for (size_t i = 0; i < argv_str.size(); i++)
		argv_c.push_back(const_cast<char*>(argv_str[i].c_str()));
	argv_c.push_back(NULL);

	// Use posix_spawnp (never unsafe COW fork() over MPI/CUDA contexts) and preserve
	// environ verbatim (NEVER overwrite CUDA_VISIBLE_DEVICES!).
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

	sock_path = candidate_sock;
	child_pid = pid;
	dev_id = device_id;
	registerClient(this);

	// Wait up to 60s for Python/PyTorch/Numba/model preload warmup
	const int max_polls = 1200;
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
			std::cerr << " WARNING: Persistent Topaz daemon failed to start on device " << device_id
			          << "; falling back to per-micrograph Topaz invocation." << std::endl;
		shutdown();
		return false;
	}

	active = true;
	if (verb > 0)
	{
		if (device_id >= 0)
			std::cout << " + Started persistent Topaz daemon on GPU " << device_id << " (" << sock_path << ")" << std::endl;
		else
			std::cout << " + Started persistent Topaz daemon on CPU (" << sock_path << ")" << std::endl;
	}
	return true;
}

void TopazDaemonClient::shutdown()
{
	unregisterClient(this);
	if (active && !sock_path.empty())
	{
		std::string resp, err;
		sendRequest("{\"cmd\":\"shutdown\"}\n", resp, NULL, err);
	}
	if (child_pid > 0)
	{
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
	active = false;
	dev_id = -1;
	sock_path.clear();
}

bool TopazDaemonClient::sendRequest(
		const std::string &json_line,
		std::string &resp_hdr,
		std::vector<unsigned char> *bin_out,
		std::string &err_out)
{
	resp_hdr.clear();
	if (bin_out != NULL)
		bin_out->clear();

	if (sock_path.empty() || sock_path.size() >= sizeof(((struct sockaddr_un*)0)->sun_path))
	{
		err_out = "Invalid Topaz daemon socket path";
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

	// Read newline-terminated JSON header plus any trailing binary bytes already received
	std::vector<unsigned char> raw_buf;
	raw_buf.reserve(4096);
	size_t nl_pos = std::string::npos;
	unsigned char tmp[8192];
	while (nl_pos == std::string::npos)
	{
		ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			err_out = std::string("recv() failed: ") + std::strerror(errno);
			close(fd);
			return false;
		}
		if (n == 0)
			break;
		const size_t prev = raw_buf.size();
		raw_buf.insert(raw_buf.end(), tmp, tmp + n);
		for (size_t i = prev; i < raw_buf.size(); i++)
		{
			if (raw_buf[i] == '\n')
			{
				nl_pos = i;
				break;
			}
		}
	}

	if (nl_pos == std::string::npos)
	{
		resp_hdr.assign(reinterpret_cast<const char*>(raw_buf.data()), raw_buf.size());
		close(fd);
		return true;
	}

	resp_hdr.assign(reinterpret_cast<const char*>(raw_buf.data()), nl_pos);

	long long bin_bytes = 0;
	if (bin_out != NULL && extractJsonIntField(resp_hdr, "bin_bytes", bin_bytes) && bin_bytes > 0)
	{
		const size_t need = (size_t)bin_bytes;
		bin_out->reserve(need);
		const size_t already = raw_buf.size() - (nl_pos + 1);
		if (already > 0)
		{
			const size_t take = std::min(already, need);
			bin_out->insert(bin_out->end(), raw_buf.begin() + (ptrdiff_t)(nl_pos + 1),
			                raw_buf.begin() + (ptrdiff_t)(nl_pos + 1 + take));
		}
		while (bin_out->size() < need)
		{
			const size_t rem = need - bin_out->size();
			ssize_t n = recv(fd, tmp, std::min(sizeof(tmp), rem), 0);
			if (n < 0)
			{
				if (errno == EINTR) continue;
				err_out = std::string("recv() binary payload failed: ") + std::strerror(errno);
				close(fd);
				return false;
			}
			if (n == 0)
			{
				err_out = "Topaz daemon closed connection before finishing binary payload";
				close(fd);
				return false;
			}
			bin_out->insert(bin_out->end(), tmp, tmp + n);
		}
	}

	close(fd);
	return true;
}

bool TopazDaemonClient::ping()
{
	std::string resp, err;
	if (!sendRequest("{\"cmd\":\"ping\"}\n", resp, NULL, err))
		return false;
	return responseIsOk(resp, err);
}

bool TopazDaemonClient::extractFromBuffer(
		const float *data,
		int height,
		int width,
		int radius,
		double threshold,
		double up_scale,
		bool do_filaments,
		int filaments_length,
		const std::string &model_override,
		std::vector<TopazPick> &picks_out,
		std::string &err_out)
{
	picks_out.clear();
	if (!active)
	{
		err_out = "Topaz daemon is not active";
		return false;
	}
	if (data == NULL || height <= 0 || width <= 0)
	{
		err_out = "Invalid input micrograph buffer";
		return false;
	}

	const size_t count = (size_t)height * (size_t)width;
	const uint64_t bytes = (uint64_t)count * sizeof(float);

	// Prefer /dev/shm with headroom; cleanly fall back to /tmp if tight/unavailable
	std::string stage_dir;
	if (access("/dev/shm", W_OK | X_OK) == 0 && hasShmSpace("/dev/shm", bytes + (128ULL << 20)))
		stage_dir = "/dev/shm";
	else
		stage_dir = "/tmp";

	const unsigned long long seq = g_topaz_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream pss;
	pss << stage_dir << "/rtopaz_in_" << (unsigned long)getuid() << "_" << (unsigned long)getpid() << "_" << seq << ".bin";
	const std::string shm_path = pss.str();

	ShmFileCleanupGuard guard{shm_path};
	if (!writeFloatBinaryFile(shm_path, data, count))
	{
		err_out = "Failed writing staged float32 buffer to " + shm_path;
		return false;
	}

	std::ostringstream req;
	req.imbue(std::locale::classic());
	req << std::setprecision(15);
	const double safe_thresh = std::isfinite(threshold) ? threshold : 0.0;
	const double safe_upscale = (std::isfinite(up_scale) && up_scale > 0.0) ? up_scale : 1.0;
	req << "{\"cmd\":\"extract\""
	    << ",\"shm_path\":\"" << jsonEscape(shm_path) << "\""
	    << ",\"height\":" << height
	    << ",\"width\":" << width
	    << ",\"unlink_input\":true"
	    << ",\"radius\":" << radius
	    << ",\"threshold\":" << safe_thresh
	    << ",\"up_scale\":" << safe_upscale
	    << ",\"down_scale\":1"
	    << ",\"do_filaments\":" << (do_filaments ? "true" : "false")
	    << ",\"filaments_length\":" << filaments_length
	    << ",\"binary\":true";
	if (!model_override.empty())
		req << ",\"model\":\"" << jsonEscape(model_override) << "\"";
	req << "}\n";

	std::string resp_hdr;
	std::vector<unsigned char> bin_payload;
	if (!sendRequest(req.str(), resp_hdr, &bin_payload, err_out))
		return false;
	if (!responseIsOk(resp_hdr, err_out))
		return false;

	long long n_picks = 0;
	if (!extractJsonIntField(resp_hdr, "n", n_picks) || n_picks < 0)
	{
		err_out = "Malformed Topaz daemon response header: " + resp_hdr;
		return false;
	}

	const size_t expected_bytes = (size_t)n_picks * 3 * sizeof(double);
	if (bin_payload.size() != expected_bytes)
	{
		err_out = "Topaz daemon binary payload size mismatch";
		return false;
	}

	picks_out.resize((size_t)n_picks);
	if (n_picks > 0)
	{
		const double *vals = reinterpret_cast<const double*>(bin_payload.data());
		for (size_t i = 0; i < (size_t)n_picks; i++)
		{
			picks_out[i].x = vals[3 * i + 0];
			picks_out[i].y = vals[3 * i + 1];
			picks_out[i].score = vals[3 * i + 2];
		}
	}
	return true;
}

bool TopazDaemonClient::writeCoordsStarAtomic(const FileName &fn_pick, const std::vector<TopazPick> &picks)
{
	if (picks.empty())
		return true;

	MetaDataTable MDout;
	for (size_t i = 0; i < picks.size(); i++)
	{
		MDout.addObject();
		MDout.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)picks[i].x);
		MDout.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)picks[i].y);
		MDout.setValue(EMDL_PARTICLE_AUTOPICK_FOM, (RFLOAT)picks[i].score);
		MDout.setValue(EMDL_PARTICLE_CLASS, 0);
		MDout.setValue(EMDL_ORIENT_PSI, (RFLOAT)0.0);
	}

	const unsigned long long seq = g_topaz_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream tss;
	tss << fn_pick << ".tmp." << (unsigned long)getpid() << "." << seq;
	const FileName fn_tmp(tss.str());

	try
	{
		MDout.write(fn_tmp);
	}
	catch (...)
	{
		unlink(fn_tmp.c_str());
		return false;
	}

	if (rename(fn_tmp.c_str(), fn_pick.c_str()) != 0)
	{
		unlink(fn_tmp.c_str());
		return false;
	}
	return true;
}
