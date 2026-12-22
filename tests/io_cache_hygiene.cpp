#include <catch2/catch.hpp>

#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "src/fftw_plan_cache.h"
#include "src/local_cache.h"
#include "src/mrcs_reader.h"
#include "src/mrcs_writer.h"

namespace
{

struct ScopedEnvVar
{
	std::string name;
	bool had_old = false;
	std::string old_val;

	ScopedEnvVar(const char *k, const char *v) : name(k)
	{
		const char *cur = std::getenv(k);
		if (cur != nullptr)
		{
			had_old = true;
			old_val = cur;
		}
		if (v != nullptr)
			::setenv(k, v, 1);
		else
			::unsetenv(k);
	}

	~ScopedEnvVar()
	{
		if (had_old)
			::setenv(name.c_str(), old_val.c_str(), 1);
		else
			::unsetenv(name.c_str());
	}
};

void removeTree(const std::string &path)
{
	struct stat st;
	if (::lstat(path.c_str(), &st) != 0)
		return;
	if (S_ISDIR(st.st_mode))
	{
		DIR *d = ::opendir(path.c_str());
		if (d != nullptr)
		{
			struct dirent *e = nullptr;
			while ((e = ::readdir(d)) != nullptr)
			{
				if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0)
					continue;
				removeTree(path + "/" + e->d_name);
			}
			::closedir(d);
		}
		::rmdir(path.c_str());
	}
	else
	{
		::unlink(path.c_str());
	}
}

std::string findFirstMetaFile(const std::string &dir)
{
	DIR *d = ::opendir(dir.c_str());
	if (!d)
		return "";
	struct dirent *e = nullptr;
	std::string found;
	while ((e = ::readdir(d)) != nullptr)
	{
		if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0)
			continue;
		std::string full = dir + "/" + e->d_name;
		struct stat st;
		if (::lstat(full.c_str(), &st) != 0)
			continue;
		if (S_ISDIR(st.st_mode))
		{
			found = findFirstMetaFile(full);
			if (!found.empty())
				break;
		}
		else if (full.size() > 5 && full.compare(full.size() - 5, 5, ".meta") == 0)
		{
			found = full;
			break;
		}
	}
	::closedir(d);
	return found;
}

std::string readFileText(const std::string &path)
{
	std::ifstream in(path);
	std::ostringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

} // namespace

TEST_CASE("Local cache boot_id invalidation, symlink resolution, and move permissions", "[io][cache]")
{
	char tmpl[] = "/tmp/relion_cache_hygiene_XXXXXX";
	char *base_c = ::mkdtemp(tmpl);
	REQUIRE(base_c != nullptr);
	const std::string base(base_c);
	const std::string cache_dir = base + "/cache";
	const std::string src_dir = base + "/src";
	REQUIRE(::mkdir(cache_dir.c_str(), 0755) == 0);
	REQUIRE(::mkdir(src_dir.c_str(), 0755) == 0);

	struct CleanupGuard {
		std::string p;
		~CleanupGuard()
		{
			relion_cache::reloadConfig();
			removeTree(p);
		}
	} cleanup{base};

	const std::string src_file = src_dir + "/stack.bin";
	{
		std::ofstream out(src_file, std::ios::binary);
		std::vector<char> payload(4096, 0x2A);
		for (size_t i = 0; i < payload.size(); ++i)
			payload[i] = static_cast<char>((i * 13 + 7) & 0xFF);
		out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
		REQUIRE(out.good());
	}

	const std::string sym_file = src_dir + "/stack_link.bin";
	REQUIRE(::symlink(src_file.c_str(), sym_file.c_str()) == 0);

	// 1) FSYNC=0 mode stamps boot_id and invalidates entries from a stale boot_id
	{
		ScopedEnvVar e1("RELION_LOCAL_CACHE", "2");
		ScopedEnvVar e2("RELION_LOCAL_CACHE_DIR", cache_dir.c_str());
		ScopedEnvVar e3("RELION_LOCAL_CACHE_GB", "1");
		ScopedEnvVar e4("RELION_LOCAL_CACHE_MIN_FREE_GB", "0");
		ScopedEnvVar e5("RELION_LOCAL_CACHE_FORCE_LOCAL", "1");
		ScopedEnvVar e6("RELION_LOCAL_CACHE_FSYNC", "0");
		relion_cache::reloadConfig();
		relion_cache::resetStats();

		REQUIRE(relion_cache::isEnabled());

		auto r1 = relion_cache::openForRead(src_file);
		REQUIRE(r1.fd >= 0);
		REQUIRE(r1.from_cache);
		int fd_flags = ::fcntl(r1.fd, F_GETFD);
		REQUIRE(fd_flags >= 0);
		CHECK((fd_flags & FD_CLOEXEC) != 0);

		std::string verr;
		CHECK(relion_cache::verifyFdAgainstSource(r1.fd, r1.source_path, 0, verr));
		::close(r1.fd);

		auto st1 = relion_cache::getStats();
		CHECK(st1.misses_populated == 1);
		CHECK(st1.hits == 0);

		// Symlink resolves to the same canonical cache entry -> cache hit
		auto r_sym = relion_cache::openForRead(sym_file);
		REQUIRE(r_sym.fd >= 0);
		REQUIRE(r_sym.from_cache);
		::close(r_sym.fd);
		auto st2 = relion_cache::getStats();
		CHECK(st2.hits == 1);

		// Verify .meta has boot_id= when FSYNC=0, and mutating boot_id forces invalidation
		const std::string meta_path = findFirstMetaFile(cache_dir);
		REQUIRE(!meta_path.empty());
		std::string meta_txt = readFileText(meta_path);
		if (::access("/proc/sys/kernel/random/boot_id", R_OK) == 0)
		{
			const size_t pos = meta_txt.find("boot_id=");
			REQUIRE(pos != std::string::npos);

			// Overwrite boot_id with a fake previous boot UUID
			size_t eol = meta_txt.find('\n', pos);
			std::string mutated = meta_txt.substr(0, pos) + "boot_id=00000000-0000-0000-0000-000000000000";
			if (eol != std::string::npos)
				mutated += meta_txt.substr(eol);
			else
				mutated += "\n";
			{
				std::ofstream mout(meta_path, std::ios::binary | std::ios::trunc);
				mout << mutated;
				REQUIRE(mout.good());
			}

			auto r_after_reboot = relion_cache::openForRead(src_file);
			REQUIRE(r_after_reboot.fd >= 0);
			REQUIRE(r_after_reboot.from_cache);
			::close(r_after_reboot.fd);
			auto st3 = relion_cache::getStats();
			CHECK(st3.misses_populated == 2);
		}

		// Relative nonexistent path must fail cleanly without creating a cache entry
		auto r_missing = relion_cache::openForRead("definitely_missing_relion_cache_test_file.mrcs");
		CHECK(r_missing.fd == -1);
		CHECK(!r_missing.from_cache);

		// ingestFromLocalFile(move_local=true) must chmod 0600 staged file to readable 0664-masked mode
		const std::string src_ingest = src_dir + "/ingest_target.bin";
		const std::string staged_file = cache_dir + "/staged_0600.bin";
		{
			std::ofstream o1(src_ingest, std::ios::binary);
			std::ofstream o2(staged_file, std::ios::binary);
			std::string body(1024, 'Z');
			o1.write(body.data(), static_cast<std::streamsize>(body.size()));
			o2.write(body.data(), static_cast<std::streamsize>(body.size()));
		}
		REQUIRE(::chmod(staged_file.c_str(), 0600) == 0);
		REQUIRE(relion_cache::ingestFromLocalFile(src_ingest, staged_file, true));

		auto r_ing = relion_cache::openForRead(src_ingest);
		REQUIRE(r_ing.fd >= 0);
		REQUIRE(r_ing.from_cache);
		struct stat blob_st;
		REQUIRE(::fstat(r_ing.fd, &blob_st) == 0);
		CHECK((blob_st.st_mode & 0444) == 0444);
		::close(r_ing.fd);
	}

	// 2) FSYNC=1 mode omits boot_id so fsynced entries persist across reboots
	{
		const std::string cache_dir_fsync = base + "/cache_fsync";
		REQUIRE(::mkdir(cache_dir_fsync.c_str(), 0755) == 0);
		ScopedEnvVar e1("RELION_LOCAL_CACHE", "1");
		ScopedEnvVar e2("RELION_LOCAL_CACHE_DIR", cache_dir_fsync.c_str());
		ScopedEnvVar e3("RELION_LOCAL_CACHE_GB", "1");
		ScopedEnvVar e4("RELION_LOCAL_CACHE_MIN_FREE_GB", "0");
		ScopedEnvVar e5("RELION_LOCAL_CACHE_FORCE_LOCAL", "1");
		ScopedEnvVar e6("RELION_LOCAL_CACHE_FSYNC", "1");
		relion_cache::reloadConfig();

		auto r = relion_cache::openForRead(src_file);
		REQUIRE(r.fd >= 0);
		REQUIRE(r.from_cache);
		::close(r.fd);

		const std::string meta_path = findFirstMetaFile(cache_dir_fsync);
		REQUIRE(!meta_path.empty());
		std::string meta_txt = readFileText(meta_path);
		CHECK(meta_txt.find("boot_id=") == std::string::npos);
	}
}

TEST_CASE("MrcsFastReader and MrcsBufferedStackWriter set FD_CLOEXEC and round-trip stacks", "[io][mrcs]")
{
	char tmpl[] = "/tmp/relion_mrcs_hygiene_XXXXXX";
	char *base_c = ::mkdtemp(tmpl);
	REQUIRE(base_c != nullptr);
	const std::string base(base_c);
	struct CleanupGuard {
		std::string p;
		~CleanupGuard()
		{
			relion_cache::reloadConfig();
			removeTree(p);
		}
	} cleanup{base};

	const std::string stack_path = base + "/test_stack.mrcs";
	const int nx = 16, ny = 16;
	std::vector<float> slice0(nx * ny), slice1(nx * ny);
	for (int i = 0; i < nx * ny; ++i)
	{
		slice0[i] = static_cast<float>(i) * 0.25f;
		slice1[i] = static_cast<float>(nx * ny - i) * 0.5f;
	}

	{
		relion_io::MrcsBufferedStackWriter writer;
		writer.open(stack_path, nx, ny, 1.5, false,
		            relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV);
		writer.appendSliceFromFP32(slice0.data());
		writer.appendSliceFromFP32(slice1.data());
		writer.finalize();
	}

	ScopedEnvVar disable_cache("RELION_LOCAL_CACHE", "0");
	relion_cache::reloadConfig();

	MrcsFastReader::MrcsFdCache cache;
	auto entry = cache.acquire(stack_path);
	REQUIRE(entry != nullptr);
	REQUIRE(entry->fd >= 0);
	int fd_flags = ::fcntl(entry->fd, F_GETFD);
	REQUIRE(fd_flags >= 0);
	CHECK((fd_flags & FD_CLOEXEC) != 0);
	CHECK(entry->meta.nx == nx);
	CHECK(entry->meta.ny == ny);
	CHECK(entry->meta.nz == 2);
	CHECK(entry->meta.mode == 2);
}

TEST_CASE("AlignedPlanCache2D and AlignedFloatPlanCache2D preserve FFTW plan thread count", "[fftw][hygiene]")
{
	const int prev = FourierTransformer::getFftwPlanThreads();
	REQUIRE(prev >= 1);

	struct ThreadRestoreGuard {
		int p;
		~ThreadRestoreGuard()
		{
			FourierTransformer::setFftwPlanThreads(p);
		}
	} restore{prev};

#if defined(HAVE_FFTW_THREADS) && !defined(MKLFFT)
	auto probeDoublePlanThreaded = []() -> bool {
		double *r = static_cast<double *>(fftw_malloc(128 * 128 * sizeof(double)));
		fftw_complex *c = static_cast<fftw_complex *>(fftw_malloc(128 * 65 * sizeof(fftw_complex)));
		fftw_plan p = fftw_plan_dft_r2c_2d(128, 128, r, c, FFTW_ESTIMATE);
		char *s = fftw_sprint_plan(p);
		bool threaded = (s != nullptr && std::strstr(s, "-thr-") != nullptr);
		std::free(s);
		fftw_destroy_plan(p);
		fftw_free(r);
		fftw_free(c);
		return threaded;
	};
	auto probeFloatPlanThreaded = []() -> bool {
		float *r = static_cast<float *>(fftwf_malloc(128 * 128 * sizeof(float)));
		fftwf_complex *c = static_cast<fftwf_complex *>(fftwf_malloc(128 * 65 * sizeof(fftwf_complex)));
		fftwf_plan p = fftwf_plan_dft_r2c_2d(128, 128, r, c, FFTW_ESTIMATE);
		char *s = fftwf_sprint_plan(p);
		bool threaded = (s != nullptr && std::strstr(s, "-thr-") != nullptr);
		std::free(s);
		fftwf_destroy_plan(p);
		fftwf_free(r);
		fftwf_free(c);
		return threaded;
	};

	fftw_init_threads();
	fftwf_init_threads();
	fftw_plan_with_nthreads(1);
	fftwf_plan_with_nthreads(1);
	FourierTransformer::setFftwPlanThreads(2);
#ifdef RELION_SINGLE_PRECISION
	REQUIRE(probeFloatPlanThreaded());
	REQUIRE(!probeDoublePlanThreaded());
#else
	REQUIRE(probeDoublePlanThreaded());
	REQUIRE(!probeFloatPlanThreaded());
#endif
#endif

	fftw_plan p_r2c = relion_fftw::AlignedPlanCache2D::getR2C(32, 32);
	fftw_plan p_c2r = relion_fftw::AlignedPlanCache2D::getC2R(32, 32);
	REQUIRE(p_r2c != nullptr);
	REQUIRE(p_c2r != nullptr);

	fftwf_plan pf_r2c = relion_fftw::AlignedFloatPlanCache2D::getR2C(32, 32);
	fftwf_plan pf_c2r = relion_fftw::AlignedFloatPlanCache2D::getUnalignedC2R(32, 32);
	REQUIRE(pf_r2c != nullptr);
	REQUIRE(pf_c2r != nullptr);

#if defined(HAVE_FFTW_THREADS) && !defined(MKLFFT)
	CHECK(FourierTransformer::getFftwPlanThreads() == 2);
#ifdef RELION_SINGLE_PRECISION
	CHECK(probeFloatPlanThreaded());
	CHECK(!probeDoublePlanThreaded());
#else
	CHECK(probeDoublePlanThreaded());
	CHECK(!probeFloatPlanThreaded());
#endif
#else
	CHECK(FourierTransformer::getFftwPlanThreads() == prev);
#endif
}
