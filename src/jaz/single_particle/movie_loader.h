#ifndef JAZ_MOVIE_LOADER_H
#define JAZ_MOVIE_LOADER_H

#include <src/image.h>
#include <src/mrcs_reader.h>
#include <src/mrcs_writer.h>
#include <src/jaz/image/buffered_image.h>
#include <src/renderEER.h>
#include <src/acc/settings.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

class MovieLoader
{
	public:

		struct DefectPlan
		{
			int w0 = 0;
			int h0 = 0;
			int d_max = 2;
			bool has_any_defect = false;
			bool needs_frame_stats = false;
			long int n_valid = 0;
			std::vector<int> defect_x;
			std::vector<int> defect_y;
		};

		// Precomputed compact defect list + needs_frame_stats check (built once per movie).
		static DefectPlan buildDefectPlan(
				const RawImage<bool>* defectivePixels,
				bool isEER)
		{
			DefectPlan plan;
			if (defectivePixels == NULL) return plan;

			const int w0 = static_cast<int>(defectivePixels->xdim);
			const int h0 = static_cast<int>(defectivePixels->ydim);
			const int d_max = isEER ? 4 : 2;
			plan.w0 = w0;
			plan.h0 = h0;
			plan.d_max = d_max;

			const bool *mask = defectivePixels->getData();
			const size_t npix = static_cast<size_t>(w0) * static_cast<size_t>(h0);

			for (int y = 0; y < h0; y++)
			{
				const bool *row = mask + static_cast<size_t>(y) * static_cast<size_t>(w0);
				for (int x = 0; x < w0; x++)
				{
					if (row[x])
					{
						plan.defect_x.push_back(x);
						plan.defect_y.push_back(y);
					}
				}
			}

			plan.n_valid = static_cast<long int>(npix) - static_cast<long int>(plan.defect_x.size());
			plan.has_any_defect = !plan.defect_x.empty();
			if (!plan.has_any_defect) return plan;

			const int min_num_ok = 6;
			const size_t nd = plan.defect_x.size();
			for (size_t k = 0; k < nd; k++)
			{
				const int x = plan.defect_x[k];
				const int y = plan.defect_y[k];
				int n_ok = 0;
				for (int dy = -d_max; dy <= d_max; dy++)
				{
					const int yy = y + dy;
					if (yy < 0 || yy >= h0) continue;
					const bool *mrow = mask + static_cast<size_t>(yy) * static_cast<size_t>(w0);
					for (int dx = -d_max; dx <= d_max; dx++)
					{
						const int xx = x + dx;
						if (xx < 0 || xx >= w0 || mrow[xx]) continue;
						n_ok++;
					}
				}
				if (n_ok <= min_num_ok)
				{
					plan.needs_frame_stats = true;
					break;
				}
			}

			return plan;
		}

		// Fast serial defect fill (eliminates stock rnd_gaus/rand OpenMP race and skips
		// full-frame mean/var scans whenever every defect pixel has > 6 valid neighbors).
		template <typename T>
		static void fixDefectsFast(
				T *frame,
				const DefectPlan& plan,
				const bool *defect_mask,
				int num_threads)
		{
			if (!plan.has_any_defect || defect_mask == NULL) return;

			const long int w0 = plan.w0;
			const long int h0 = plan.h0;
			const long int pixCt = w0 * h0;

			RFLOAT frame_mean = 0.0;
			RFLOAT frame_std = 0.0;

			if (plan.needs_frame_stats && plan.n_valid > 1)
			{
				long int n_valid = 0;
				double sum = 0.0;
				#pragma omp parallel for reduction(+:sum, n_valid) num_threads(num_threads) if(num_threads > 1)
				for (long int n = 0; n < pixCt; ++n)
				{
					if (!defect_mask[n])
					{
						sum += static_cast<double>(frame[n]);
						n_valid++;
					}
				}
				frame_mean = (n_valid > 0) ? (sum / static_cast<double>(n_valid)) : 0.0;

				double var = 0.0;
				#pragma omp parallel for reduction(+:var) num_threads(num_threads) if(num_threads > 1)
				for (long int n = 0; n < pixCt; ++n)
				{
					if (!defect_mask[n])
					{
						const double d = static_cast<double>(frame[n]) - frame_mean;
						var += d * d;
					}
				}
				frame_std = (n_valid > 1) ? std::sqrt(var / static_cast<double>(n_valid - 1)) : 0.0;
			}

			const int min_num_ok = 6;
			const int d_max = plan.d_max;
			const int PBUF_SIZE = 100;
			RFLOAT pbuf[PBUF_SIZE];
			const size_t nd = plan.defect_x.size();

			// Strictly serial fill in exact row-major order -> zero rand()/rnd_gaus() data race
			for (size_t k = 0; k < nd; k++)
			{
				const int x = plan.defect_x[k];
				const int y = plan.defect_y[k];
				int n_ok = 0;

				for (int dy = -d_max; dy <= d_max; dy++)
				{
					const int yy = y + dy;
					if (yy < 0 || yy >= h0) continue;
					const bool *mrow = defect_mask + static_cast<size_t>(yy) * static_cast<size_t>(w0);
					const T *frow = frame + static_cast<size_t>(yy) * static_cast<size_t>(w0);
					for (int dx = -d_max; dx <= d_max; dx++)
					{
						const int xx = x + dx;
						if (xx < 0 || xx >= w0 || mrow[xx]) continue;
						pbuf[n_ok++] = static_cast<RFLOAT>(frow[xx]);
					}
				}

				if (n_ok > min_num_ok)
				{
					frame[static_cast<size_t>(y) * static_cast<size_t>(w0) + static_cast<size_t>(x)] =
						static_cast<T>(pbuf[rand() % n_ok]);
				}
				else
				{
					frame[static_cast<size_t>(y) * static_cast<size_t>(w0) + static_cast<size_t>(x)] =
						static_cast<T>(rnd_gaus(frame_mean, frame_std));
				}
			}
		}

		// Check extension helpers (case-insensitive)
		static std::string getLowerExtension(const std::string &fn)
		{
			FileName f(fn);
			std::string ext = f.getFileFormat();
			for (char &c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
			return ext;
		}

		static bool isTiffFile(const std::string &fn)
		{
			const std::string ext = getLowerExtension(fn);
			return (ext == "tif" || ext == "tiff");
		}

		static bool isUncompressedMrcFile(const std::string &fn)
		{
			if (CompressedMRCReader::isCompressedMRC(fn)) return false;
			const std::string ext = getLowerExtension(fn);
			return (ext == "mrc" || ext == "mrcs");
		}

		// Clean filesystem path (strip optional ":tif" / ":mrcs" suffix)
		static std::string cleanMoviePath(const std::string &fn)
		{
			return FileName(fn).removeFileFormat();
		}

		// Read an entire file sequentially into raw_bytes (returns false on error or cancel)
		static bool readWholeFileSequential(
				const std::string &path,
				std::vector<unsigned char> &out_bytes,
				uint64_t max_bytes,
				const std::atomic<bool> *cancel_flag = NULL)
		{
			struct stat st;
			if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
				return false;

			const uint64_t fsize = static_cast<uint64_t>(st.st_size);
			if (fsize > max_bytes)
				return false;

			int fd = ::open(path.c_str(), O_RDONLY);
			if (fd < 0) return false;

			struct FdCloser {
				int fd;
				explicit FdCloser(int f) : fd(f) {}
				~FdCloser() {
					if (fd >= 0) {
#ifdef POSIX_FADV_DONTNEED
						(void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
						::close(fd);
					}
				}
			} guard(fd);

#ifdef POSIX_FADV_SEQUENTIAL
			(void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

			out_bytes.resize(static_cast<size_t>(fsize));
			size_t done = 0;
			const size_t chunk = (4ULL << 20);
			while (done < static_cast<size_t>(fsize))
			{
				if (cancel_flag != NULL && cancel_flag->load(std::memory_order_relaxed))
				{
					out_bytes.clear();
					return false;
				}
				const size_t want = std::min(chunk, static_cast<size_t>(fsize) - done);
				const ssize_t r = ::read(fd, out_bytes.data() + done, want);
				if (r < 0)
				{
					if (errno == EINTR) continue;
					out_bytes.clear();
					return false;
				}
				if (r == 0)
				{
					out_bytes.clear();
					return false;
				}
				done += static_cast<size_t>(r);
			}
			return true;
		}

		// Reusable random-access movie payload for alternating --B_parts > 0 mode & prefetch
		// (NEVER holds CompressedMRCReader and NEVER holds whitened movie[p][f]).
		struct ReusableMoviePayload
		{
			std::string movieFn;
			bool isEER = false;
			bool isTiff = false;
			bool isMrc = false;
			int eer_upsampling = -1;
			int eer_grouping = -1;
			int frame0 = 0;
			int fc = 0;

			std::shared_ptr<std::vector<unsigned char>> raw_bytes; // for in-memory TIFF or MRC
			std::vector<toff_t> tiff_dir_offsets;                  // pre-indexed IFD offsets for TIFF_IN_MEM
			bool tiff_uniform_strips_checked = false;
			bool tiff_uniform_strips_val = false;
			std::shared_ptr<EERRenderer> eer_renderer;             // for EER (already opened & read)
			bool eer_frames_loaded = false;
			std::exception_ptr exc;

			void clear()
			{
				movieFn.clear();
				isEER = isTiff = isMrc = false;
				eer_upsampling = eer_grouping = -1;
				frame0 = fc = 0;
				raw_bytes.reset();
				tiff_dir_offsets.clear();
				tiff_uniform_strips_checked = false;
				tiff_uniform_strips_val = false;
				eer_renderer.reset();
				eer_frames_loaded = false;
				exc = nullptr;
			}
		};

		// Shared in-memory TIFFClientOpen cursor & helper (used by AsyncMoviePrefetcher and MovieStreamSession)
		struct MemTiffCursor
		{
			const unsigned char *data;
			toff_t size;
			toff_t pos;
		};

		static tsize_t memTiffReadCb(thandle_t h, tdata_t buf, tsize_t len)
		{
			MemTiffCursor *c = static_cast<MemTiffCursor*>(h);
			if (len <= 0 || c->pos >= c->size) return 0;
			const toff_t avail = c->size - c->pos;
			const toff_t n = (static_cast<toff_t>(len) < avail) ? static_cast<toff_t>(len) : avail;
			std::memcpy(buf, c->data + c->pos, static_cast<size_t>(n));
			c->pos += n;
			return static_cast<tsize_t>(n);
		}
		static tsize_t memTiffWriteCb(thandle_t, tdata_t, tsize_t) { return static_cast<tsize_t>(-1); }
		static toff_t memTiffSeekCb(thandle_t h, toff_t off, int whence)
		{
			MemTiffCursor *c = static_cast<MemTiffCursor*>(h);
			int64_t base = 0;
			if (whence == SEEK_SET) base = 0;
			else if (whence == SEEK_CUR) base = static_cast<int64_t>(c->pos);
			else if (whence == SEEK_END) base = static_cast<int64_t>(c->size);
			else return static_cast<toff_t>(-1);
			const int64_t target = base + static_cast<int64_t>(off);
			if (target < 0 || target > static_cast<int64_t>(c->size))
				return static_cast<toff_t>(-1);
			c->pos = static_cast<toff_t>(target);
			return c->pos;
		}
		static int memTiffCloseCb(thandle_t) { return 0; }
		static toff_t memTiffSizeCb(thandle_t h) { return static_cast<MemTiffCursor*>(h)->size; }
		static int memTiffMapCb(thandle_t, tdata_t*, toff_t*) { return 0; }
		static void memTiffUnmapCb(thandle_t, tdata_t, toff_t) {}

		static TIFF* openMemTiffHandle(const std::string &name, MemTiffCursor &cursor)
		{
			return TIFFClientOpen(
				name.c_str(), "rm", &cursor,
				memTiffReadCb, memTiffWriteCb, memTiffSeekCb,
				memTiffCloseCb, memTiffSizeCb, memTiffMapCb, memTiffUnmapCb);
		}

		// Pre-index all TIFF IFD offsets and check uniform strip geometry on a background thread.
		static void preindexMemTiff(
			const std::string &movieFn,
			const std::vector<unsigned char> &bytes,
			std::vector<toff_t> &out_offsets,
			bool &out_uniform_checked,
			bool &out_uniform_val,
			const std::atomic<bool> *cancel_flag)
		{
			out_offsets.clear();
			out_uniform_checked = false;
			out_uniform_val = false;
			if (bytes.empty()) return;

			EERRenderer::silenceTIFFWarnings();
			MemTiffCursor cur{bytes.data(), static_cast<toff_t>(bytes.size()), 0};
			TIFF *t = openMemTiffHandle(movieFn, cur);
			if (t == NULL) return;

			if (!TIFFIsTiled(t))
			{
				uint32_t width = 0, length = 0, rps = 0;
				uint16_t bps = 0, sf = 0, spp = 1, comp = 0;
				if (TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &width) == 1 &&
				    TIFFGetField(t, TIFFTAG_IMAGELENGTH, &length) == 1)
				{
					TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &bps);
					TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLEFORMAT, &sf);
					TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &spp);
					TIFFGetFieldDefaulted(t, TIFFTAG_ROWSPERSTRIP, &rps);
					TIFFGetFieldDefaulted(t, TIFFTAG_COMPRESSION, &comp);

					const uint32_t ns = TIFFNumberOfStrips(t);
					const uint64_t expected_sb = (rps > 0 && (bps % 8) == 0)
						? (static_cast<uint64_t>(width) * std::min<uint32_t>(length, rps) * (bps / 8))
						: 0ULL;
					const bool supported_strip_comp =
						(comp == COMPRESSION_LZW || comp == COMPRESSION_ADOBE_DEFLATE
						 || comp == COMPRESSION_DEFLATE || comp == COMPRESSION_NONE);
					bool uniform_strips = (spp == 1 && rps > 0 && ns >= 2
						&& ns == 1u + (length - 1u) / rps
						&& supported_strip_comp
						&& expected_sb > 0 && expected_sb <= (4u << 20)
						&& TIFFStripSize(t) == static_cast<tmsize_t>(expected_sb));

					bool cancelled = false;
					do {
						if (cancel_flag && cancel_flag->load(std::memory_order_relaxed))
						{
							cancelled = true;
							break;
						}
						if (uniform_strips)
						{
							uint32_t fw = 0, fh = 0, fr = 0;
							uint16_t fb = 0, fs = 0, fsp = 1, fc_t = 0;
							TIFFGetField(t, TIFFTAG_IMAGEWIDTH, &fw);
							TIFFGetField(t, TIFFTAG_IMAGELENGTH, &fh);
							TIFFGetFieldDefaulted(t, TIFFTAG_ROWSPERSTRIP, &fr);
							TIFFGetFieldDefaulted(t, TIFFTAG_BITSPERSAMPLE, &fb);
							TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLEFORMAT, &fs);
							TIFFGetFieldDefaulted(t, TIFFTAG_SAMPLESPERPIXEL, &fsp);
							TIFFGetFieldDefaulted(t, TIFFTAG_COMPRESSION, &fc_t);
							if (fw != width || fh != length || fr != rps || fb != bps
							    || fs != sf || fsp != spp || fc_t != comp || TIFFIsTiled(t)
							    || TIFFNumberOfStrips(t) != ns)
							{
								uniform_strips = false;
							}
						}
						out_offsets.push_back(TIFFCurrentDirOffset(t));
					} while (TIFFReadDirectory(t) != 0);

					if (cancelled)
					{
						out_offsets.clear();
					}
					else if (!out_offsets.empty())
					{
						out_uniform_checked = true;
						out_uniform_val = uniform_strips;
					}
				}
			}
			TIFFClose(t);
		}

		// Per-node MPI-aware available RAM helper (bytes) for bounding prefetch /
		// in-memory TIFF / FFT scratch on 64 GiB RAM nodes.
		static uint64_t getPerRankAvailableRamBytes(int local_mpi_ranks = 1, uint64_t reserved_bytes = 0)
		{
			const uint64_t avail = relion_io::getAvailableRamBytes();
			const uint64_t r = static_cast<uint64_t>(std::max(1, local_mpi_ranks));
			const uint64_t per_rank = avail / r;
			return (per_rank > reserved_bytes) ? (per_rank - reserved_bytes) : 0ULL;
		}

		// Strict RAII 1-movie-ahead async raw-file prefetcher (NEVER runs CompressedMRCReader).
		class AsyncMoviePrefetcher
		{
		public:
			struct Request
			{
				std::string movieFn;
				bool isEER = false;
				int eer_upsampling = -1;
				int eer_grouping = -1;
				int frame0 = 0;
				int fc = 0; // <= 0 means read through end of movie (supported for EER/clamp)
				bool clamp_frames = false;
			};

			AsyncMoviePrefetcher()
				: cancel_(false), has_req_(false), busy_(false), has_ready_(false),
				  local_mpi_ranks_(1), reserved_ram_bytes_(0) {}

			void setRamBudget(int local_mpi_ranks, uint64_t reserved_bytes = 0)
			{
				std::lock_guard<std::mutex> lk(mu_);
				local_mpi_ranks_ = std::max(1, local_mpi_ranks);
				reserved_ram_bytes_ = reserved_bytes;
			}

			~AsyncMoviePrefetcher()
			{
				stop();
			}

			AsyncMoviePrefetcher(const AsyncMoviePrefetcher&) = delete;
			AsyncMoviePrefetcher& operator=(const AsyncMoviePrefetcher&) = delete;

			void startWorkerIfNeeded()
			{
				if (!worker_.joinable())
				{
					cancel_.store(false, std::memory_order_relaxed);
					worker_ = std::thread(&AsyncMoviePrefetcher::workerLoop, this);
				}
			}

			// Runtime toggle for Wave 2 1-movie look-ahead NFS prefetch (MotionCorr & Polishing):
			//   0 = off, 1 = on (default), 2 = live self-check verifying prefetched bytes vs direct read
			static inline int getMoviePrefetchMode()
			{
				static const int mode = []() -> int {
					const char *e = std::getenv("RELION_MOVIE_PREFETCH");
					if (e == NULL || e[0] == '\0')
						return 1;
					int v = std::atoi(e);
					if (v < 0) return 0;
					if (v > 2) return 2;
					return v;
				}();
				return mode;
			}

			void enqueue(const Request &req)
			{
				if (getMoviePrefetchMode() <= 0)
					return;
				if (req.movieFn.empty())
					return;
				const bool is_comp_mrc = CompressedMRCReader::isCompressedMRC(req.movieFn);
				if (!req.isEER && !is_comp_mrc && !isTiffFile(req.movieFn) && !isUncompressedMrcFile(req.movieFn))
					return;

				startWorkerIfNeeded();
				{
					std::lock_guard<std::mutex> lk(mu_);
					pending_req_ = req;
					has_req_ = true;
				}
				cv_.notify_one();
			}

			bool take(const std::string &movieFn, ReusableMoviePayload &out)
			{
				std::unique_lock<std::mutex> lk(mu_);
				// Wait if the worker is currently prefetching THIS exact movie
				cv_done_.wait(lk, [&]() {
					if (cancel_.load(std::memory_order_relaxed)) return true;
					if (has_ready_ && ready_.movieFn == movieFn) return true;
					if (busy_ && active_fn_ == movieFn) return false;
					if (has_req_ && pending_req_.movieFn == movieFn) return false;
					return true;
				});

				if (self_check_err_)
				{
					std::exception_ptr e = self_check_err_;
					self_check_err_ = nullptr;
					lk.unlock();
					std::rethrow_exception(e);
				}
				if (has_ready_ && ready_.movieFn == movieFn)
				{
					out = std::move(ready_);
					ready_.clear();
					has_ready_ = false;
					return true;
				}
				return false;
			}

			void stop()
			{
				cancel_.store(true, std::memory_order_relaxed);
				{
					std::lock_guard<std::mutex> lk(mu_);
					has_req_ = false;
				}
				cv_.notify_all();
				cv_done_.notify_all();
				if (worker_.joinable())
				{
					worker_.join();
				}
				std::lock_guard<std::mutex> lk(mu_);
				ready_.clear();
				has_ready_ = false;
				busy_ = false;
			}

		private:
			void workerLoop()
			{
#ifdef _OPENMP
				// Never spawn OpenMP teams inside background movie prefetcher
				omp_set_num_threads(1);
#endif
				bool verified_once = false;
				while (true)
				{
					Request req;
					{
						std::unique_lock<std::mutex> lk(mu_);
						cv_.wait(lk, [&]() {
							return cancel_.load(std::memory_order_relaxed) || has_req_;
						});
						if (cancel_.load(std::memory_order_relaxed))
							return;
						req = pending_req_;
						has_req_ = false;
						busy_ = true;
						active_fn_ = req.movieFn;
						// Drop any old unused prefetched payload immediately to bound RAM
						ready_.clear();
						has_ready_ = false;
					}

					ReusableMoviePayload result;
					result.movieFn = req.movieFn;
					result.isEER = req.isEER;
					result.eer_upsampling = req.eer_upsampling;
					result.eer_grouping = req.eer_grouping;
					result.frame0 = req.frame0;
					result.fc = req.fc;

					bool ok = false;
					try
					{
						int lmr = 1;
						uint64_t rsv = 0;
						{
							std::lock_guard<std::mutex> lk(mu_);
							lmr = local_mpi_ranks_;
							rsv = reserved_ram_bytes_;
						}
						const uint64_t avail_ram = getPerRankAvailableRamBytes(lmr, rsv);
						uint64_t max_cap = (4ULL << 30);
						if (const char *cap_env = std::getenv("RELION_MOVIE_PREFETCH_MAX_MB"))
						{
							long mb = std::strtol(cap_env, NULL, 10);
							if (mb >= 64 && mb <= 32768)
								max_cap = static_cast<uint64_t>(mb) << 20;
						}
						const uint64_t prefetch_cap = std::min<uint64_t>(
							max_cap, static_cast<uint64_t>(avail_ram * 0.25));

						const std::string clean_path = cleanMoviePath(req.movieFn);
						if (CompressedMRCReader::isCompressedMRC(req.movieFn))
						{
#ifdef POSIX_FADV_WILLNEED
							struct stat cst;
							if (prefetch_cap > 0 && ::stat(clean_path.c_str(), &cst) == 0 && S_ISREG(cst.st_mode) &&
							    cst.st_size > 0 && static_cast<uint64_t>(cst.st_size) <= prefetch_cap)
							{
								int fd = ::open(clean_path.c_str(), O_RDONLY);
								if (fd >= 0)
								{
									(void)::posix_fadvise(fd, 0, cst.st_size, POSIX_FADV_WILLNEED);
									::close(fd);
								}
							}
#endif
						}
						else
						{
						struct stat st;
						if (prefetch_cap > 0 && ::stat(clean_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
						    st.st_size > 0 && static_cast<uint64_t>(st.st_size) <= prefetch_cap)
						{
							if (req.isEER)
							{
								if (req.eer_upsampling > 0 && req.eer_grouping > 0)
								{
									EERRenderer::silenceTIFFWarnings();
									auto r = std::make_shared<EERRenderer>();
									r->read(req.movieFn, req.eer_upsampling);
									const int total_grouped = r->getNFrames() / req.eer_grouping;
									int eff_fc = req.fc;
									if (eff_fc <= 0)
										eff_fc = std::max(0, total_grouped - req.frame0);
									else if (req.clamp_frames)
										eff_fc = std::max(0, std::min(eff_fc, total_grouped - req.frame0));

									const int f_start_1 = req.frame0 * req.eer_grouping + 1;
									const int f_end_1   = (req.frame0 + eff_fc) * req.eer_grouping;
									if (eff_fc > 0 && f_end_1 <= r->getNFrames())
									{
										r->setFramesOfInterest(f_start_1, f_end_1);
										// Trigger lazyReadFrames() safely only when not cancelled!
										if (!cancel_.load(std::memory_order_relaxed))
										{
											MultidimArray<float> dummy_probe;
											// Rendering 1 single raw EER frame triggers lazyReadFrames() in background!
											r->renderFrames(f_start_1, f_start_1, dummy_probe);
											result.fc = eff_fc;
											result.eer_renderer = std::move(r);
											result.eer_frames_loaded = true;
											ok = true;
										}
									}
								}
							}
							else if (isTiffFile(req.movieFn) || isUncompressedMrcFile(req.movieFn))
							{
								auto bytes = std::make_shared<std::vector<unsigned char>>();
								if (readWholeFileSequential(clean_path, *bytes, prefetch_cap, &cancel_))
								{
									if (getMoviePrefetchMode() == 2 && !verified_once && !cancel_.load(std::memory_order_relaxed))
									{
										std::vector<unsigned char> ref_bytes;
										if (!readWholeFileSequential(clean_path, ref_bytes, prefetch_cap, &cancel_))
										{
											if (!cancel_.load(std::memory_order_relaxed))
											{
												std::lock_guard<std::mutex> lk(mu_);
												self_check_err_ = std::make_exception_ptr(RelionError(
													"RELION_MOVIE_PREFETCH=2 reference read failed on " + clean_path, __FILE__, __LINE__));
											}
										}
										else if (ref_bytes.size() != bytes->size() ||
										         (!ref_bytes.empty() && std::memcmp(ref_bytes.data(), bytes->data(), ref_bytes.size()) != 0))
										{
											std::lock_guard<std::mutex> lk(mu_);
											self_check_err_ = std::make_exception_ptr(RelionError(
												"RELION_MOVIE_PREFETCH=2 bitwise self-check FAILED on " + clean_path, __FILE__, __LINE__));
										}
										else
										{
											std::fprintf(stderr, "[RELION_MOVIE_PREFETCH=2] PASS verified %zu bytes on %s\n",
											             ref_bytes.size(), clean_path.c_str());
											verified_once = true;
										}
									}
									result.raw_bytes = std::move(bytes);
									result.isTiff = isTiffFile(req.movieFn);
									result.isMrc  = isUncompressedMrcFile(req.movieFn);
									if (result.isTiff && getPolishGpuAsyncMode() >= 1 && !cancel_.load(std::memory_order_relaxed))
									{
										preindexMemTiff(
											req.movieFn, *result.raw_bytes,
											result.tiff_dir_offsets,
											result.tiff_uniform_strips_checked,
											result.tiff_uniform_strips_val,
											&cancel_);
									}
									ok = true;
								}
							}
						}
						}
					}
					catch (...)
					{
						result.exc = std::current_exception();
						ok = true;
					}

					{
						std::lock_guard<std::mutex> lk(mu_);
						busy_ = false;
						active_fn_.clear();
						if (ok && !cancel_.load(std::memory_order_relaxed))
						{
							ready_ = std::move(result);
							has_ready_ = true;
						}
					}
					cv_done_.notify_all();
				}
			}

			std::thread worker_;
			std::mutex mu_;
			std::condition_variable cv_;
			std::condition_variable cv_done_;
			std::atomic<bool> cancel_;
			Request pending_req_;
			bool has_req_;
			bool busy_;
			std::string active_fn_;
			ReusableMoviePayload ready_;
			bool has_ready_;
			int local_mpi_ranks_;
			uint64_t reserved_ram_bytes_;
			std::exception_ptr self_check_err_;
		};

		// =========================================================================
		// Single-open streaming movie reader supporting:
		//  1. Parallel in-memory TIFFClientOpen (ALL 6 rwTIFF.h formats incl. 4-bit IMOD!)
		//  2. Single-open sequential disk TIFFOpen (fallback for --sbs or > RAM budget)
		//  3. Batched parallel EER rendering (MemAvailable-sized batch, setFramesOfInterest)
		//  4. Single-open MRC/MRCS streaming (from RAM buffer or pread)
		//  5. CompressedMRCReader sequential streaming
		//  6. Generic Image<float>::read fallback (tiled TIFF or exotic formats)
		// =========================================================================
		class MovieStreamSession
		{
		public:
			enum class Kind
			{
				NONE,
				TIFF_IN_MEM,
				TIFF_DISK_SEQ,
				EER,
				MRC_FAST,
				COMPRESSED_MRC,
				FALLBACK
			};

			enum class TiffPixelFormat
			{
				UHalf4Bit,
				UChar8,
				SChar8,
				UShort16,
				SShort16,
				Float32
			};

			struct MemTiffCursor
			{
				const unsigned char *data = NULL;
				toff_t size = 0;
				toff_t pos = 0;
			};

			struct ScopedTiffHandle
			{
				TIFF *t = NULL;
				explicit ScopedTiffHandle(TIFF *tp = NULL) : t(tp) {}
				~ScopedTiffHandle() { close(); }
				void close() { if (t != NULL) { TIFFClose(t); t = NULL; } }
				ScopedTiffHandle(const ScopedTiffHandle&) = delete;
				ScopedTiffHandle& operator=(const ScopedTiffHandle&) = delete;
			};

			struct ScopedTiffBuf
			{
				tdata_t ptr = NULL;
				size_t cap = 0;
				ScopedTiffBuf() = default;
				~ScopedTiffBuf() { if (ptr != NULL) { _TIFFfree(ptr); ptr = NULL; } }
				void ensure(size_t n)
				{
					if (n <= cap) return;
					if (ptr != NULL) { _TIFFfree(ptr); ptr = NULL; cap = 0; }
					if (n > 0)
					{
						ptr = _TIFFmalloc(static_cast<tmsize_t>(n));
						if (ptr == NULL)
							REPORT_ERROR("MovieStreamSession: _TIFFmalloc failed");
						cap = n;
					}
				}
				ScopedTiffBuf(const ScopedTiffBuf&) = delete;
				ScopedTiffBuf& operator=(const ScopedTiffBuf&) = delete;
			};

			MovieStreamSession() = default;

			~MovieStreamSession()
			{
				close();
			}

			MovieStreamSession(const MovieStreamSession&) = delete;
			MovieStreamSession& operator=(const MovieStreamSession&) = delete;

			void releaseRawBytes()
			{
				mem_tiff_handles_.clear();
				mem_tiff_sbufs_.clear();
				mem_tiff_cursors_.clear();
				raw_bytes_.reset();
				tiff_dir_offsets_.clear();
				mrc_slice_buf_.clear();
				mrc_slice_buf_.shrink_to_fit();
			}

			void close()
			{
				disk_tiff_.close();
				disk_tiff_handles_.clear();
				disk_tiff_sbufs_.clear();
				mem_tiff_handles_.clear();
				mem_tiff_sbufs_.clear();
				mem_tiff_cursors_.clear();
				if (mrc_fd_ >= 0)
				{
#ifdef POSIX_FADV_DONTNEED
					(void)::posix_fadvise(mrc_fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
					::close(mrc_fd_);
					mrc_fd_ = -1;
				}
				comp_reader_.reset();
				eer_renderer_.reset();
				raw_bytes_.reset();
				tiff_dir_offsets_.clear();
				tiff_uniform_strips_ = false;
				tiff_rows_per_strip_ = 0;
				tiff_nstrips_ = 0;
				tiff_strip_bytes_ = 0;
				mrc_slice_buf_.clear();
				kind_ = Kind::NONE;
			}

			static tsize_t memTiffRead(thandle_t h, tdata_t buf, tsize_t len)
			{
				MemTiffCursor *c = static_cast<MemTiffCursor*>(h);
				if (len <= 0 || c->pos >= c->size) return 0;
				const toff_t avail = c->size - c->pos;
				const toff_t n = (static_cast<toff_t>(len) < avail) ? static_cast<toff_t>(len) : avail;
				std::memcpy(buf, c->data + c->pos, static_cast<size_t>(n));
				c->pos += n;
				return static_cast<tsize_t>(n);
			}
			static tsize_t memTiffWrite(thandle_t, tdata_t, tsize_t) { return static_cast<tsize_t>(-1); }
			static toff_t memTiffSeek(thandle_t h, toff_t off, int whence)
			{
				MemTiffCursor *c = static_cast<MemTiffCursor*>(h);
				int64_t base = 0;
				if (whence == SEEK_SET) base = 0;
				else if (whence == SEEK_CUR) base = static_cast<int64_t>(c->pos);
				else if (whence == SEEK_END) base = static_cast<int64_t>(c->size);
				else return static_cast<toff_t>(-1);
				const int64_t target = base + static_cast<int64_t>(off);
				if (target < 0 || target > static_cast<int64_t>(c->size))
					return static_cast<toff_t>(-1);
				c->pos = static_cast<toff_t>(target);
				return c->pos;
			}
			static int memTiffClose(thandle_t) { return 0; }
			static toff_t memTiffSize(thandle_t h) { return static_cast<MemTiffCursor*>(h)->size; }
			static int memTiffMap(thandle_t, tdata_t*, toff_t*) { return 0; }
			static void memTiffUnmap(thandle_t, tdata_t, toff_t) {}

			static TIFF* openMemTiff(const std::string &name, MemTiffCursor &cursor)
			{
				return TIFFClientOpen(
					name.c_str(), "rm", &cursor,
					memTiffRead, memTiffWrite, memTiffSeek,
					memTiffClose, memTiffSize, memTiffMap, memTiffUnmap);
			}

			static bool detectTiffFormat(
					uint32_t width, uint32_t length,
					uint16_t bitsPerSample, uint16_t sampleFormat,
					TiffPixelFormat &fmt, long int &logical_w)
			{
				const bool packed_4bit = (bitsPerSample == 8 && (
					(width == 5760  && length == 8184)  || (width == 8184  && length == 5760) ||
					(width == 4092  && length == 11520) || (width == 11520 && length == 4092) ||
					(width == 3710  && length == 7676)  || (width == 7676  && length == 3710) ||
					(width == 3838  && length == 7420)  || (width == 7420  && length == 3838)));

				if (packed_4bit)
				{
					fmt = TiffPixelFormat::UHalf4Bit;
					logical_w = static_cast<long int>(width) * 2;
					return true;
				}
				logical_w = static_cast<long int>(width);
				if (bitsPerSample == 8 && sampleFormat == SAMPLEFORMAT_UINT)
				{
					fmt = TiffPixelFormat::UChar8;
					return true;
				}
				if (bitsPerSample == 8 && sampleFormat == SAMPLEFORMAT_INT)
				{
					fmt = TiffPixelFormat::SChar8;
					return true;
				}
				if (bitsPerSample == 16 && sampleFormat == SAMPLEFORMAT_UINT)
				{
					fmt = TiffPixelFormat::UShort16;
					return true;
				}
				if (bitsPerSample == 16 && sampleFormat == SAMPLEFORMAT_INT)
				{
					fmt = TiffPixelFormat::SShort16;
					return true;
				}
				if (bitsPerSample == 32 && sampleFormat == SAMPLEFORMAT_IEEEFP)
				{
					fmt = TiffPixelFormat::Float32;
					return true;
				}
				return false;
			}

			// Fused TIFF strip decode + Y-flip + optional hot-pixel clip + gain + optional negation.
			// Default negate=true matches Bayesian Polishing (-double(gain) * double(val)).
			// MotionCorr uses negate=false and optional gain_f32 (+float(val) * float(gain)).
			static void decodeTiffStripFused(
					const unsigned char *sbuf,
					size_t n_logical_pix,
					size_t pix_offset,
					long int w0,
					long int h0,
					TiffPixelFormat fmt,
					const RFLOAT *gain_ptr,
					RFLOAT hot,
					float *dst_frame,
					bool negate = true,
					const float *gain_f32_ptr = NULL)
			{
				const size_t total_pix = static_cast<size_t>(w0) * static_cast<size_t>(h0);
				if (pix_offset + n_logical_pix > total_pix)
				{
					REPORT_ERROR("MovieStreamSession: TIFF strip exceeds frame dimensions.");
				}

				const bool useGainD = (gain_ptr != NULL);
				const bool useGainF = (gain_f32_ptr != NULL);
				const bool doHot = (hot > 0.0);
				const size_t sw = static_cast<size_t>(w0);

				if ((pix_offset % sw) == 0 && (n_logical_pix % sw) == 0)
				{
					const long int start_row = static_cast<long int>(pix_offset / sw);
					const long int n_rows = static_cast<long int>(n_logical_pix / sw);

					// Fast positive-sign MotionCorr path: exact +float(val) * float(gain) (or raw float)
					if (!negate && !doHot && !useGainD)
					{
						switch (fmt)
						{
							case TiffPixelFormat::UHalf4Bit:
							{
								const size_t row_bytes = sw / 2;
								for (long int r = 0; r < n_rows; r++)
								{
									const long int y_mrc = h0 - 1 - (start_row + r);
									float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
									const unsigned char *src_row = sbuf + static_cast<size_t>(r) * row_bytes;
									if (useGainF)
									{
										const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
										for (size_t b = 0; b < row_bytes; b++)
										{
											const unsigned char byte = src_row[b];
											dst_row[2 * b]     = static_cast<float>(byte & 15u) * g_row[2 * b];
											dst_row[2 * b + 1] = static_cast<float>((byte >> 4) & 15u) * g_row[2 * b + 1];
										}
									}
									else
									{
										for (size_t b = 0; b < row_bytes; b++)
										{
											const unsigned char byte = src_row[b];
											dst_row[2 * b]     = static_cast<float>(byte & 15u);
											dst_row[2 * b + 1] = static_cast<float>((byte >> 4) & 15u);
										}
									}
								}
								return;
							}
							case TiffPixelFormat::UChar8:
							{
								const uint8_t *src = reinterpret_cast<const uint8_t*>(sbuf);
								for (long int r = 0; r < n_rows; r++)
								{
									const long int y_mrc = h0 - 1 - (start_row + r);
									float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
									const uint8_t *s_row = src + static_cast<size_t>(r) * sw;
									if (useGainF)
									{
										const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]) * g_row[x];
									}
									else
									{
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]);
									}
								}
								return;
							}
							case TiffPixelFormat::SChar8:
							{
								const int8_t *src = reinterpret_cast<const int8_t*>(sbuf);
								for (long int r = 0; r < n_rows; r++)
								{
									const long int y_mrc = h0 - 1 - (start_row + r);
									float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
									const int8_t *s_row = src + static_cast<size_t>(r) * sw;
									if (useGainF)
									{
										const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]) * g_row[x];
									}
									else
									{
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]);
									}
								}
								return;
							}
							case TiffPixelFormat::UShort16:
							{
								const uint16_t *src = reinterpret_cast<const uint16_t*>(sbuf);
								for (long int r = 0; r < n_rows; r++)
								{
									const long int y_mrc = h0 - 1 - (start_row + r);
									float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
									const uint16_t *s_row = src + static_cast<size_t>(r) * sw;
									if (useGainF)
									{
										const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]) * g_row[x];
									}
									else
									{
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]);
									}
								}
								return;
							}
							case TiffPixelFormat::SShort16:
							{
								const int16_t *src = reinterpret_cast<const int16_t*>(sbuf);
								for (long int r = 0; r < n_rows; r++)
								{
									const long int y_mrc = h0 - 1 - (start_row + r);
									float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
									const int16_t *s_row = src + static_cast<size_t>(r) * sw;
									if (useGainF)
									{
										const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]) * g_row[x];
									}
									else
									{
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = static_cast<float>(s_row[x]);
									}
								}
								return;
							}
							case TiffPixelFormat::Float32:
							{
								const float *src = reinterpret_cast<const float*>(sbuf);
								for (long int r = 0; r < n_rows; r++)
								{
									const long int y_mrc = h0 - 1 - (start_row + r);
									float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
									const float *s_row = src + static_cast<size_t>(r) * sw;
									if (useGainF)
									{
										const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
										for (size_t x = 0; x < sw; x++)
											dst_row[x] = s_row[x] * g_row[x];
									}
									else
									{
										std::memcpy(dst_row, s_row, sw * sizeof(float));
									}
								}
								return;
							}
						}
					}

					// Fast negative-sign polishing path with exact float32 gain (shared MovieGain::floatCopy)
					if (negate && !doHot && useGainF && (fmt == TiffPixelFormat::UChar8 || fmt == TiffPixelFormat::UShort16))
					{
						if (fmt == TiffPixelFormat::UChar8)
						{
							const uint8_t *src = reinterpret_cast<const uint8_t*>(sbuf);
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
								const uint8_t *s_row = src + static_cast<size_t>(r) * sw;
								for (size_t x = 0; x < sw; x++)
									dst_row[x] = -(g_row[x] * static_cast<float>(s_row[x]));
							}
						}
						else
						{
							const uint16_t *src = reinterpret_cast<const uint16_t*>(sbuf);
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const float *g_row = gain_f32_ptr + static_cast<size_t>(y_mrc) * sw;
								const uint16_t *s_row = src + static_cast<size_t>(r) * sw;
								for (size_t x = 0; x < sw; x++)
									dst_row[x] = -(g_row[x] * static_cast<float>(s_row[x]));
							}
						}
						return;
					}

					const bool useGain = useGainD;
					const RFLOAT sign = negate ? static_cast<RFLOAT>(-1.0) : static_cast<RFLOAT>(1.0);
					switch (fmt)
					{
						case TiffPixelFormat::UHalf4Bit:
						{
							const size_t row_bytes = sw / 2;
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const RFLOAT *g_row = useGain ? (gain_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const float *gf_row = useGainF ? (gain_f32_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const unsigned char *src_row = sbuf + static_cast<size_t>(r) * row_bytes;
								for (size_t b = 0; b < row_bytes; b++)
								{
									const unsigned char byte = src_row[b];
									RFLOAT v0 = static_cast<RFLOAT>(byte & 15u);
									RFLOAT v1 = static_cast<RFLOAT>((byte >> 4) & 15u);
									if (doHot) { if (v0 > hot) v0 = hot; if (v1 > hot) v1 = hot; }
									const RFLOAT g0 = useGain ? g_row[2 * b] : (useGainF ? static_cast<RFLOAT>(gf_row[2 * b]) : static_cast<RFLOAT>(1.0));
									const RFLOAT g1 = useGain ? g_row[2 * b + 1] : (useGainF ? static_cast<RFLOAT>(gf_row[2 * b + 1]) : static_cast<RFLOAT>(1.0));
									dst_row[2 * b]     = static_cast<float>((sign * g0) * v0);
									dst_row[2 * b + 1] = static_cast<float>((sign * g1) * v1);
								}
							}
							break;
						}
						case TiffPixelFormat::UChar8:
						{
							const uint8_t *src = reinterpret_cast<const uint8_t*>(sbuf);
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const RFLOAT *g_row = useGain ? (gain_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const float *gf_row = useGainF ? (gain_f32_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const uint8_t *s_row = src + static_cast<size_t>(r) * sw;
								for (size_t x = 0; x < sw; x++)
								{
									RFLOAT v = static_cast<RFLOAT>(s_row[x]);
									if (doHot && v > hot) v = hot;
									const RFLOAT g = useGain ? g_row[x] : (useGainF ? static_cast<RFLOAT>(gf_row[x]) : static_cast<RFLOAT>(1.0));
									dst_row[x] = static_cast<float>((sign * g) * v);
								}
							}
							break;
						}
						case TiffPixelFormat::SChar8:
						{
							const int8_t *src = reinterpret_cast<const int8_t*>(sbuf);
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const RFLOAT *g_row = useGain ? (gain_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const float *gf_row = useGainF ? (gain_f32_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const int8_t *s_row = src + static_cast<size_t>(r) * sw;
								for (size_t x = 0; x < sw; x++)
								{
									RFLOAT v = static_cast<RFLOAT>(s_row[x]);
									if (doHot && v > hot) v = hot;
									const RFLOAT g = useGain ? g_row[x] : (useGainF ? static_cast<RFLOAT>(gf_row[x]) : static_cast<RFLOAT>(1.0));
									dst_row[x] = static_cast<float>((sign * g) * v);
								}
							}
							break;
						}
						case TiffPixelFormat::UShort16:
						{
							const uint16_t *src = reinterpret_cast<const uint16_t*>(sbuf);
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const RFLOAT *g_row = useGain ? (gain_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const float *gf_row = useGainF ? (gain_f32_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const uint16_t *s_row = src + static_cast<size_t>(r) * sw;
								for (size_t x = 0; x < sw; x++)
								{
									RFLOAT v = static_cast<RFLOAT>(s_row[x]);
									if (doHot && v > hot) v = hot;
									const RFLOAT g = useGain ? g_row[x] : (useGainF ? static_cast<RFLOAT>(gf_row[x]) : static_cast<RFLOAT>(1.0));
									dst_row[x] = static_cast<float>((sign * g) * v);
								}
							}
							break;
						}
						case TiffPixelFormat::SShort16:
						{
							const int16_t *src = reinterpret_cast<const int16_t*>(sbuf);
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const RFLOAT *g_row = useGain ? (gain_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const float *gf_row = useGainF ? (gain_f32_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const int16_t *s_row = src + static_cast<size_t>(r) * sw;
								for (size_t x = 0; x < sw; x++)
								{
									RFLOAT v = static_cast<RFLOAT>(s_row[x]);
									if (doHot && v > hot) v = hot;
									const RFLOAT g = useGain ? g_row[x] : (useGainF ? static_cast<RFLOAT>(gf_row[x]) : static_cast<RFLOAT>(1.0));
									dst_row[x] = static_cast<float>((sign * g) * v);
								}
							}
							break;
						}
						case TiffPixelFormat::Float32:
						{
							const float *src = reinterpret_cast<const float*>(sbuf);
							for (long int r = 0; r < n_rows; r++)
							{
								const long int y_mrc = h0 - 1 - (start_row + r);
								float *dst_row = dst_frame + static_cast<size_t>(y_mrc) * sw;
								const RFLOAT *g_row = useGain ? (gain_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const float *gf_row = useGainF ? (gain_f32_ptr + static_cast<size_t>(y_mrc) * sw) : NULL;
								const float *s_row = src + static_cast<size_t>(r) * sw;
								for (size_t x = 0; x < sw; x++)
								{
									RFLOAT v = static_cast<RFLOAT>(s_row[x]);
									if (doHot && v > hot) v = hot;
									const RFLOAT g = useGain ? g_row[x] : (useGainF ? static_cast<RFLOAT>(gf_row[x]) : static_cast<RFLOAT>(1.0));
									dst_row[x] = static_cast<float>((sign * g) * v);
								}
							}
							break;
						}
					}
					return;
				}

				// General unaligned strip fallback
				const RFLOAT sign = negate ? static_cast<RFLOAT>(-1.0) : static_cast<RFLOAT>(1.0);
				for (size_t k = 0; k < n_logical_pix; k++)
				{
					RFLOAT v = 0.0;
					switch (fmt)
					{
						case TiffPixelFormat::UHalf4Bit:
						{
							const unsigned char byte = sbuf[k >> 1];
							v = static_cast<RFLOAT>((k & 1u) ? ((byte >> 4) & 15u) : (byte & 15u));
							break;
						}
						case TiffPixelFormat::UChar8:   v = static_cast<RFLOAT>(reinterpret_cast<const uint8_t*>(sbuf)[k]); break;
						case TiffPixelFormat::SChar8:   v = static_cast<RFLOAT>(reinterpret_cast<const int8_t*>(sbuf)[k]); break;
						case TiffPixelFormat::UShort16: v = static_cast<RFLOAT>(reinterpret_cast<const uint16_t*>(sbuf)[k]); break;
						case TiffPixelFormat::SShort16: v = static_cast<RFLOAT>(reinterpret_cast<const int16_t*>(sbuf)[k]); break;
						case TiffPixelFormat::Float32:  v = static_cast<RFLOAT>(reinterpret_cast<const float*>(sbuf)[k]); break;
					}
					if (doHot && v > hot) v = hot;
					const size_t idx = pix_offset + k;
					const long int y_mrc = h0 - 1 - static_cast<long int>(idx / sw);
					const size_t x = idx % sw;
					const size_t dst_idx = static_cast<size_t>(y_mrc) * sw + x;
					if (!negate && !doHot && !useGainD)
					{
						dst_frame[dst_idx] = useGainF
							? (static_cast<float>(v) * gain_f32_ptr[dst_idx])
							: static_cast<float>(v);
					}
					else
					{
						const RFLOAT g = useGainD ? gain_ptr[dst_idx] : (useGainF ? static_cast<RFLOAT>(gain_f32_ptr[dst_idx]) : static_cast<RFLOAT>(1.0));
						dst_frame[dst_idx] = static_cast<float>((sign * g) * v);
					}
				}
			}

			void decodeCurrentTiffDir(TIFF *ftiff, ScopedTiffBuf &sbuf, float *dst_frame) const
			{
				uint32_t cur_w = 0, cur_h = 0;
				uint16_t cur_sf = 0, cur_bps = 0;
				if (TIFFGetField(ftiff, TIFFTAG_IMAGEWIDTH, &cur_w) != 1 ||
				    TIFFGetField(ftiff, TIFFTAG_IMAGELENGTH, &cur_h) != 1)
				{
					REPORT_ERROR(movieFn_ + ": The input TIFF file does not have the width or height field.");
				}
				TIFFGetFieldDefaulted(ftiff, TIFFTAG_BITSPERSAMPLE, &cur_bps);
				TIFFGetFieldDefaulted(ftiff, TIFFTAG_SAMPLEFORMAT, &cur_sf);
				if (cur_w != tiff_raw_w_ || cur_h != tiff_raw_h_ ||
				    cur_bps != tiff_bps_ || cur_sf != tiff_sf_)
				{
					REPORT_ERROR(movieFn_ + ": All frames in a TIFF should have same width, height and pixel format.\n");
				}

				const tsize_t stripSize = TIFFStripSize(ftiff);
				if (stripSize <= 0)
					REPORT_ERROR("MovieStreamSession: invalid TIFF strip size in " + movieFn_);
				sbuf.ensure(static_cast<size_t>(stripSize));
				const tstrip_t nstrips = TIFFNumberOfStrips(ftiff);
				size_t haveread_n = 0;

				for (tstrip_t strip = 0; strip < nstrips; strip++)
				{
					const tsize_t actually_read = TIFFReadEncodedStrip(ftiff, strip, sbuf.ptr, stripSize);
					if (actually_read == -1)
						REPORT_ERROR(std::string("Failed to read an image data from ") + movieFn_);
					size_t actually_read_n = static_cast<size_t>(actually_read) * 8ULL / static_cast<size_t>(tiff_bps_);
					if (tiff_fmt_ == TiffPixelFormat::UHalf4Bit)
						actually_read_n *= 2ULL;

					decodeTiffStripFused(
						static_cast<const unsigned char*>(sbuf.ptr),
						actually_read_n, haveread_n, w0_, h0_, tiff_fmt_,
						gain_ptr_, hot_, dst_frame, negate_, gain_f32_ptr_);
					haveread_n += actually_read_n;
				}
			}

			// Open movie ONCE (optionally reusing prefetched or alternating-mode payload).
			// For EER movies, caller can access getEerRenderer() BEFORE setting gain/defects
			// (e.g. to loadEERGain on the SAME EERRenderer without opening the .eer file twice!).
			// If numFrames <= 0 (EER or clamp_frames=true), reads through the end of the movie.
			void openHeader(
					const std::string &movieFn,
					int frame0,
					int numFrames,
					bool isEER,
					int eer_upsampling,
					int eer_grouping,
					bool saveMem,
					int num_threads,
					ReusableMoviePayload *reusable = NULL,
					bool clamp_frames = false,
					int local_mpi_ranks = 1)
			{
				close();
				movieFn_ = movieFn;
				frame0_ = frame0;
				fc_ = numFrames;
				total_frames_ = 0;
				isEER_ = isEER;
				eer_upsampling_ = eer_upsampling;
				eer_grouping_ = eer_grouping;
				saveMem_ = saveMem;
				num_threads_ = std::max(1, num_threads);
				local_mpi_ranks_ = std::max(1, local_mpi_ranks);
				eer_eager_loaded_ = false;
				disk_tiff_cur_frame_ = -1;

				auto resolveFrames = [&](int total_avail, const char *err_prefix) -> bool
				{
					total_frames_ = total_avail;
					if (numFrames <= 0)
					{
						fc_ = std::max(0, total_avail - frame0);
						return true;
					}
					if (clamp_frames)
					{
						fc_ = std::max(0, std::min(numFrames, total_avail - frame0));
						return true;
					}
					if (total_avail < frame0 + numFrames)
					{
						REPORT_ERROR_STR(err_prefix << " insufficient number of frames in " << movieFn
							<< " (found: " << total_avail << ", expected: " << frame0 + numFrames << ")");
					}
					fc_ = numFrames;
					return true;
				};

				if (reusable != NULL && reusable->exc != nullptr)
				{
					std::rethrow_exception(reusable->exc);
				}

				if (isEER)
				{
					if (eer_grouping <= 0)
						REPORT_ERROR("MovieStreamSession: eer_grouping must be positive for EER movie " + movieFn);
					EERRenderer::silenceTIFFWarnings();
					bool reused = false;
					if (reusable != NULL && reusable->isEER && reusable->eer_renderer &&
					    reusable->movieFn == movieFn &&
					    reusable->eer_upsampling == eer_upsampling &&
					    reusable->eer_grouping == eer_grouping &&
					    reusable->frame0 == frame0)
					{
						const int total_grouped = reusable->eer_renderer->getNFrames() / eer_grouping;
						int desired_fc = numFrames;
						if (desired_fc <= 0)
							desired_fc = std::max(0, total_grouped - frame0);
						else if (clamp_frames)
							desired_fc = std::max(0, std::min(desired_fc, total_grouped - frame0));

						if (reusable->fc == desired_fc)
						{
							eer_renderer_ = reusable->eer_renderer;
							eer_eager_loaded_ = reusable->eer_frames_loaded;
							total_frames_ = total_grouped;
							fc_ = desired_fc;
							reused = true;
						}
					}
					if (!reused)
					{
						eer_renderer_ = std::make_shared<EERRenderer>();
						eer_renderer_->read(movieFn, eer_upsampling);
						const int total_grouped = eer_renderer_->getNFrames() / eer_grouping;
						resolveFrames(total_grouped, "MovieStreamSession:");
						if (fc_ > 0)
						{
							const int f_start_1 = frame0 * eer_grouping + 1;
							const int f_end_1   = (frame0 + fc_) * eer_grouping;
							if (f_end_1 > eer_renderer_->getNFrames())
							{
								REPORT_ERROR_STR("MovieStreamSession: insufficient EER frames in " << movieFn
									<< " (found: " << eer_renderer_->getNFrames()
									<< ", expected: " << f_end_1 << ")");
							}
							eer_renderer_->setFramesOfInterest(f_start_1, f_end_1);
						}
					}
					w0_ = eer_renderer_->getWidth();
					h0_ = eer_renderer_->getHeight();
					kind_ = Kind::EER;
					computeBatchSize();
					return;
				}

				if (CompressedMRCReader::isCompressedMRC(movieFn))
				{
					comp_reader_.reset(new CompressedMRCReader());
					comp_reader_->read(movieFn, num_threads_);
					const auto &hdr = comp_reader_->Ihead();
					if (hdr.zdim > 1)
					{
						REPORT_ERROR_STR("MovieLoader::readDense: the file " << movieFn
							<< " looks like a 3D image and not a stack (the slices are along the Z dimension instead of N)");
					}
					resolveFrames(static_cast<int>(hdr.ndim), "MovieLoader::readDense:");
					w0_ = hdr.xdim;
					h0_ = hdr.ydim;
					kind_ = Kind::COMPRESSED_MRC;
					computeBatchSize();
					return;
				}

				const std::string clean_path = cleanMoviePath(movieFn);

				// Fast path 1: TIFF (.tif / .tiff)
				if (isTiffFile(movieFn))
				{
					EERRenderer::silenceTIFFWarnings();
					const uint64_t avail_ram = getPerRankAvailableRamBytes(local_mpi_ranks_);
					const uint64_t tiff_ram_cap = std::min<uint64_t>(
						2ULL << 30, static_cast<uint64_t>(avail_ram * 0.15));

					// Try in-memory TIFFClientOpen (1 sequential NAS read + --j parallel LZW decode!)
					bool reusable_uniform_checked = false;
					bool reusable_uniform_val = false;
					if (!saveMem)
					{
						if (reusable != NULL && reusable->isTiff && reusable->raw_bytes &&
						    reusable->movieFn == movieFn)
						{
							raw_bytes_ = reusable->raw_bytes;
							tiff_dir_offsets_ = reusable->tiff_dir_offsets;
							reusable_uniform_checked = reusable->tiff_uniform_strips_checked;
							reusable_uniform_val = reusable->tiff_uniform_strips_val;
						}
						else
						{
							auto bytes = std::make_shared<std::vector<unsigned char>>();
							if (readWholeFileSequential(clean_path, *bytes, tiff_ram_cap, NULL))
							{
								raw_bytes_ = std::move(bytes);
							}
						}
					}

					if (raw_bytes_ && !raw_bytes_->empty())
					{
						MemTiffCursor cur{raw_bytes_->data(), static_cast<toff_t>(raw_bytes_->size()), 0};
						ScopedTiffHandle ftiff(openMemTiff(movieFn, cur));
						if (ftiff.t != NULL && !TIFFIsTiled(ftiff.t))
						{
							uint32_t width = 0, length = 0, rps = 0;
							uint16_t bps = 0, sf = 0, spp = 1, comp = 0;
							if (TIFFGetField(ftiff.t, TIFFTAG_IMAGEWIDTH, &width) != 1 ||
							    TIFFGetField(ftiff.t, TIFFTAG_IMAGELENGTH, &length) != 1)
							{
								REPORT_ERROR("The input TIFF file does not have the width or height field.");
							}
							TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_BITSPERSAMPLE, &bps);
							TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_SAMPLEFORMAT, &sf);
							TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_SAMPLESPERPIXEL, &spp);
							TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_ROWSPERSTRIP, &rps);
							TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_COMPRESSION, &comp);

							long int logical_w = 0;
							TiffPixelFormat fmt;
							if (!detectTiffFormat(width, length, bps, sf, fmt, logical_w))
							{
								std::cerr << "Unsupported TIFF format in " << movieFn
								          << ": sample format = " << sf << ", bits per sample = " << bps << std::endl;
								REPORT_ERROR("Unsupported TIFF format.\n");
							}

							const uint32_t ns = TIFFNumberOfStrips(ftiff.t);
							const uint64_t expected_sb = (rps > 0 && (bps % 8) == 0)
								? (static_cast<uint64_t>(width) * std::min<uint32_t>(length, rps) * (bps / 8))
								: 0ULL;
							const bool supported_strip_comp =
								(comp == COMPRESSION_LZW || comp == COMPRESSION_ADOBE_DEFLATE
								 || comp == COMPRESSION_DEFLATE || comp == COMPRESSION_NONE);
							bool uniform_strips = (spp == 1 && rps > 0 && ns >= 2
								&& ns == 1u + (length - 1u) / rps
								&& supported_strip_comp
								&& expected_sb > 0 && expected_sb <= (4u << 20)
								&& TIFFStripSize(ftiff.t) == static_cast<tmsize_t>(expected_sb));

							if (tiff_dir_offsets_.empty())
							{
								if (numFrames > 0)
									tiff_dir_offsets_.reserve(static_cast<size_t>(frame0 + numFrames + 8));
								do {
									if (uniform_strips)
									{
										uint32_t fw = 0, fh = 0, fr = 0;
										uint16_t fb = 0, fs = 0, fsp = 1, fc_t = 0;
										TIFFGetField(ftiff.t, TIFFTAG_IMAGEWIDTH, &fw);
										TIFFGetField(ftiff.t, TIFFTAG_IMAGELENGTH, &fh);
										TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_ROWSPERSTRIP, &fr);
										TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_BITSPERSAMPLE, &fb);
										TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_SAMPLEFORMAT, &fs);
										TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_SAMPLESPERPIXEL, &fsp);
										TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_COMPRESSION, &fc_t);
										if (fw != width || fh != length || fr != rps || fb != bps
										    || fs != sf || fsp != spp || fc_t != comp || TIFFIsTiled(ftiff.t)
										    || TIFFNumberOfStrips(ftiff.t) != ns)
										{
											uniform_strips = false;
										}
									}
									tiff_dir_offsets_.push_back(TIFFCurrentDirOffset(ftiff.t));
								} while (TIFFReadDirectory(ftiff.t) != 0);
							}
							else if (reusable_uniform_checked)
							{
								uniform_strips = uniform_strips && reusable_uniform_val;
							}
							else
							{
								// Reused offsets from prefetch/cache without pre-checked uniform flag:
								// check all dirs quickly (O(fc) header peeks in RAM).
								for (size_t di = 0; uniform_strips && di < tiff_dir_offsets_.size(); di++)
								{
									if (!TIFFSetSubDirectory(ftiff.t, tiff_dir_offsets_[di])) { uniform_strips = false; break; }
									uint32_t fw = 0, fh = 0, fr = 0;
									uint16_t fb = 0, fs = 0, fsp = 1, fc_t = 0;
									TIFFGetField(ftiff.t, TIFFTAG_IMAGEWIDTH, &fw);
									TIFFGetField(ftiff.t, TIFFTAG_IMAGELENGTH, &fh);
									TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_ROWSPERSTRIP, &fr);
									TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_BITSPERSAMPLE, &fb);
									TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_SAMPLEFORMAT, &fs);
									TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_SAMPLESPERPIXEL, &fsp);
									TIFFGetFieldDefaulted(ftiff.t, TIFFTAG_COMPRESSION, &fc_t);
									if (fw != width || fh != length || fr != rps || fb != bps
									    || fs != sf || fsp != spp || fc_t != comp || TIFFIsTiled(ftiff.t)
									    || TIFFNumberOfStrips(ftiff.t) != ns)
									{
										uniform_strips = false;
									}
								}
							}

							resolveFrames(static_cast<int>(tiff_dir_offsets_.size()), "MovieLoader::readDense:");

							w0_ = logical_w;
							h0_ = static_cast<long int>(length);
							tiff_raw_w_ = width;
							tiff_raw_h_ = length;
							tiff_bps_ = bps;
							tiff_sf_ = sf;
							tiff_fmt_ = fmt;
							tiff_rows_per_strip_ = rps;
							tiff_nstrips_ = ns;
							tiff_strip_bytes_ = expected_sb;
							tiff_uniform_strips_ = uniform_strips;
							kind_ = Kind::TIFF_IN_MEM;
							computeBatchSize();
							return;
						}
						// Tiled TIFF or unusual handle -> drop raw_bytes and fall back cleanly
						raw_bytes_.reset();
						tiff_dir_offsets_.clear();
					}

					// Sequential single-open disk TIFF (when saveMem or TIFF > RAM cap)
					TIFF *t = TIFFOpen(clean_path.c_str(), "r");
					if (t != NULL)
					{
						if (!TIFFIsTiled(t))
						{
							disk_tiff_.t = t;
							uint32_t width = 0, length = 0, rps = 0;
							uint16_t bps = 0, sf = 0, spp = 1, comp = 0;
							if (TIFFGetField(disk_tiff_.t, TIFFTAG_IMAGEWIDTH, &width) != 1 ||
							    TIFFGetField(disk_tiff_.t, TIFFTAG_IMAGELENGTH, &length) != 1)
							{
								REPORT_ERROR("The input TIFF file does not have the width or height field.");
							}
							TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_BITSPERSAMPLE, &bps);
							TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_SAMPLEFORMAT, &sf);
							TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_SAMPLESPERPIXEL, &spp);
							TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_ROWSPERSTRIP, &rps);
							TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_COMPRESSION, &comp);

							long int logical_w = 0;
							TiffPixelFormat fmt;
							if (!detectTiffFormat(width, length, bps, sf, fmt, logical_w))
							{
								std::cerr << "Unsupported TIFF format in " << movieFn
								          << ": sample format = " << sf << ", bits per sample = " << bps << std::endl;
								REPORT_ERROR("Unsupported TIFF format.\n");
							}

							const uint32_t ns = TIFFNumberOfStrips(disk_tiff_.t);
							const uint64_t expected_sb = (rps > 0 && (bps % 8) == 0)
								? (static_cast<uint64_t>(width) * std::min<uint32_t>(length, rps) * (bps / 8))
								: 0ULL;
							const bool supported_strip_comp =
								(comp == COMPRESSION_LZW || comp == COMPRESSION_ADOBE_DEFLATE
								 || comp == COMPRESSION_DEFLATE || comp == COMPRESSION_NONE);
							bool uniform_strips = (spp == 1 && rps > 0 && ns >= 2
								&& ns == 1u + (length - 1u) / rps
								&& supported_strip_comp
								&& expected_sb > 0 && expected_sb <= (4u << 20)
								&& TIFFStripSize(disk_tiff_.t) == static_cast<tmsize_t>(expected_sb));

							// O(N) single pass to index all IFD offsets and discover total frame count
							tiff_dir_offsets_.clear();
							do {
								if (uniform_strips)
								{
									uint32_t fw = 0, fh = 0, fr = 0;
									uint16_t fb = 0, fs = 0, fsp = 1, fc_t = 0;
									TIFFGetField(disk_tiff_.t, TIFFTAG_IMAGEWIDTH, &fw);
									TIFFGetField(disk_tiff_.t, TIFFTAG_IMAGELENGTH, &fh);
									TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_ROWSPERSTRIP, &fr);
									TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_BITSPERSAMPLE, &fb);
									TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_SAMPLEFORMAT, &fs);
									TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_SAMPLESPERPIXEL, &fsp);
									TIFFGetFieldDefaulted(disk_tiff_.t, TIFFTAG_COMPRESSION, &fc_t);
									if (fw != width || fh != length || fr != rps || fb != bps
									    || fs != sf || fsp != spp || fc_t != comp || TIFFIsTiled(disk_tiff_.t)
									    || TIFFNumberOfStrips(disk_tiff_.t) != ns)
									{
										uniform_strips = false;
									}
								}
								tiff_dir_offsets_.push_back(TIFFCurrentDirOffset(disk_tiff_.t));
							} while (TIFFReadDirectory(disk_tiff_.t) != 0);

							resolveFrames(static_cast<int>(tiff_dir_offsets_.size()), "MovieLoader::readDense:");
							if (fc_ > 0 && frame0 < static_cast<int>(tiff_dir_offsets_.size()))
							{
								if (TIFFSetSubDirectory(disk_tiff_.t, tiff_dir_offsets_[frame0]) == 0)
								{
									if (TIFFSetDirectory(disk_tiff_.t, static_cast<tdir_t>(frame0)) == 0)
									{
										REPORT_ERROR_STR("MovieLoader::readDense: insufficient number of frames in " << movieFn
											<< " (cannot seek to frame " << frame0 << ")");
									}
								}
								disk_tiff_cur_frame_ = frame0;
							}
							else
							{
								disk_tiff_cur_frame_ = -1;
							}

							w0_ = logical_w;
							h0_ = static_cast<long int>(length);
							tiff_raw_w_ = width;
							tiff_raw_h_ = length;
							tiff_bps_ = bps;
							tiff_sf_ = sf;
							tiff_fmt_ = fmt;
							tiff_rows_per_strip_ = rps;
							tiff_nstrips_ = ns;
							tiff_strip_bytes_ = expected_sb;
							tiff_uniform_strips_ = uniform_strips;
							tiff_clean_path_ = clean_path;
							kind_ = Kind::TIFF_DISK_SEQ;
							computeBatchSize();
							return;
						}
						else
						{
							TIFFClose(t);
						}
					}
				}

				// Fast path 2: Uncompressed MRC / MRCS
				if (isUncompressedMrcFile(movieFn))
				{
					// Use prefetched raw bytes if available
					if (!saveMem && reusable != NULL && reusable->isMrc && reusable->raw_bytes &&
					    reusable->movieFn == movieFn && reusable->raw_bytes->size() >= 1024)
					{
						if (parseMrcHeaderFromBuf(reusable->raw_bytes->data(), reusable->raw_bytes->size(), mrc_meta_))
						{
							resolveFrames(static_cast<int>(mrc_meta_.nz), "MovieLoader::readDense:");
							const uint64_t need_bytes = mrc_meta_.data_offset
								+ static_cast<uint64_t>(frame0 + fc_) * static_cast<uint64_t>(mrc_meta_.slice_bytes);
							if (need_bytes <= reusable->raw_bytes->size())
							{
								raw_bytes_ = reusable->raw_bytes;
								w0_ = mrc_meta_.nx;
								h0_ = mrc_meta_.ny;
								kind_ = Kind::MRC_FAST;
								computeBatchSize();
								return;
							}
						}
					}

					int fd = ::open(clean_path.c_str(), O_RDONLY);
					if (fd >= 0)
					{
						if (MrcsFastReader::parseMrcHeader(fd, mrc_meta_))
						{
							if (!clamp_frames && numFrames > 0 && mrc_meta_.nz < frame0 + numFrames)
							{
								::close(fd);
								REPORT_ERROR_STR("MovieLoader::readDense: insufficient number of frames in " << movieFn
									<< " (found: " << mrc_meta_.nz << ", expected: " << frame0 + numFrames << ")");
							}
							resolveFrames(static_cast<int>(mrc_meta_.nz), "MovieLoader::readDense:");
#ifdef POSIX_FADV_SEQUENTIAL
							(void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
							mrc_fd_ = fd;
							w0_ = mrc_meta_.nx;
							h0_ = mrc_meta_.ny;
							kind_ = Kind::MRC_FAST;
							computeBatchSize();
							return;
						}
						::close(fd);
					}
				}

				// Fallback path (tiled TIFF or other image formats supported by Image<float>)
				Image<float> mgStack;
				mgStack.read(movieFn, false, -1, false, true);
				if (mgStack.data.zdim > 1)
				{
					REPORT_ERROR_STR("MovieLoader::readDense: the file " << movieFn
						<< " looks like a 3D image and not a stack (the slices are along the Z dimension instead of N)");
				}
				resolveFrames(static_cast<int>(mgStack.data.ndim), "MovieLoader::readDense:");
				w0_ = mgStack.data.xdim;
				h0_ = mgStack.data.ydim;
				kind_ = Kind::FALLBACK;
				computeBatchSize();
			}

			void attachCorrections(
					const RawImage<RFLOAT>* gainRef,
					const RawImage<bool>* defectivePixels,
					const DefectPlan *precomputedPlan,
					RFLOAT hot,
					bool negate = true,
					const float *gain_f32 = NULL)
			{
				const std::string tag = "MovieLoader::readDense: ";
				gain_ptr_ = NULL;
				gain_f32_ptr_ = gain_f32;
				negate_ = negate;
				defect_mask_ptr_ = NULL;
				hot_ = isEER_ ? static_cast<RFLOAT>(-1.0) : hot;

				if (gainRef != NULL)
				{
					if (w0_ != gainRef->xdim || h0_ != gainRef->ydim)
					{
						REPORT_ERROR_STR(tag << "incompatible gain reference - size (x = " << gainRef->xdim
							<< ", y = " << gainRef->ydim << ") is different from " << movieFn_
							<< " (x = " << w0_ << ", y = " << h0_ << ")");
					}
					gain_ptr_ = gainRef->getData();
				}

				if (defectivePixels != NULL)
				{
					if (w0_ != defectivePixels->xdim || h0_ != defectivePixels->ydim)
					{
						REPORT_ERROR_STR(tag << "incompatible defect mask - size (x = " << defectivePixels->xdim
							<< ", y = " << defectivePixels->ydim << ") is different from " << movieFn_
							<< " (x = " << w0_ << ", y = " << h0_ << ")");
					}
					defect_mask_ptr_ = defectivePixels->getData();
					if (precomputedPlan != NULL)
						defect_plan_ = *precomputedPlan;
					else
						defect_plan_ = buildDefectPlan(defectivePixels, isEER_);
				}
				else
				{
					defect_plan_ = DefectPlan();
				}
			}

			// Decode frames [f_start, f_start + count) (relative to frame0_) directly into caller-owned
			// float buffers dst_ptrs[0..count-1] (each of length w0_ * h0_). Zero intermediate copies!
			// If override_threads > 0, limits OpenMP threads for this call without changing batch_size_.
			void readBatchInto(int f_start, int count, float * const *dst_ptrs, int override_threads = -1)
			{
				if (count <= 0) return;
				const size_t npix = static_cast<size_t>(w0_) * static_cast<size_t>(h0_);
				const int eff_threads = (override_threads > 0) ? override_threads : num_threads_;
				const bool use_async_tiff = (getPolishGpuAsyncMode() >= 1);

				auto ensureMemTiffPool = [&](int nt_need, size_t min_sbuf) -> int
				{
					while (static_cast<int>(mem_tiff_handles_.size()) < nt_need)
					{
						std::unique_ptr<MovieLoader::MemTiffCursor> cur(
							new MovieLoader::MemTiffCursor{raw_bytes_->data(), static_cast<toff_t>(raw_bytes_->size()), 0});
						TIFF *h = MovieLoader::openMemTiffHandle(movieFn_, *cur);
						if (h == NULL) break;
						mem_tiff_cursors_.push_back(std::move(cur));
						mem_tiff_handles_.emplace_back(new ScopedTiffHandle(h));
						mem_tiff_sbufs_.emplace_back(new ScopedTiffBuf());
					}
					const int got = std::min(nt_need, static_cast<int>(mem_tiff_handles_.size()));
					if (min_sbuf > 0)
					{
						for (int i = 0; i < got; i++)
							mem_tiff_sbufs_[i]->ensure(min_sbuf);
					}
					return got;
				};

				switch (kind_)
				{
					case Kind::TIFF_IN_MEM:
					{
						// Strip-parallel multi-handle decode: when RELION_POLISH_GPU_ASYNC >= 1,
						// run strip-parallel for ALL uniform-strip TIFF batches (not only num_threads > count)
						// and reuse persistent per-thread TIFFClientOpen handles + strip buffers across batches.
						if (tiff_uniform_strips_ && tiff_nstrips_ >= 2 &&
						    (eff_threads > count || (use_async_tiff && eff_threads > 1)))
						{
							const long total_tasks = static_cast<long>(count) * static_cast<long>(tiff_nstrips_);
							const int nt = static_cast<int>(std::min<long>(eff_threads, total_tasks));
							const size_t raw_bps_bytes = static_cast<size_t>(tiff_bps_ / 8);

							if (use_async_tiff)
							{
								const int active_nt = ensureMemTiffPool(nt, static_cast<size_t>(tiff_strip_bytes_));
								if (active_nt >= 1)
								{
									const long chunk = std::max<long>(1, std::min<long>(32, total_tasks / std::max(1, 4 * active_nt)));
									std::atomic<bool> failed(false);
									std::exception_ptr first_exc = nullptr;

									#pragma omp parallel num_threads(active_nt) if(active_nt > 1)
									{
										const int tid = omp_get_thread_num();
										TIFF *ftiff = mem_tiff_handles_[tid]->t;
										ScopedTiffBuf &sbuf = *mem_tiff_sbufs_[tid];

										#pragma omp for schedule(dynamic, chunk)
										for (long task = 0; task < total_tasks; task++)
										{
											if (failed.load(std::memory_order_relaxed)) continue;
											try
											{
												const int b = static_cast<int>(task / static_cast<long>(tiff_nstrips_));
												const uint32_t strip = static_cast<uint32_t>(task % static_cast<long>(tiff_nstrips_));
												const int abs_f = frame0_ + f_start + b;
												const toff_t dir = tiff_dir_offsets_[abs_f];
												if (TIFFCurrentDirOffset(ftiff) != dir && TIFFSetSubDirectory(ftiff, dir) == 0)
													REPORT_ERROR("MovieStreamSession: TIFF seek failed in " + movieFn_);

												const long y0 = static_cast<long>(strip) * static_cast<long>(tiff_rows_per_strip_);
												const long nrows = std::min<long>(h0_ - y0, static_cast<long>(tiff_rows_per_strip_));
												const tmsize_t expect_bytes = static_cast<tmsize_t>(nrows * static_cast<long>(tiff_raw_w_) * static_cast<long>(raw_bps_bytes));
												const tmsize_t got = TIFFReadEncodedStrip(ftiff, strip, sbuf.ptr, expect_bytes);
												if (got != expect_bytes)
													REPORT_ERROR("Failed to read strip data from " + movieFn_);

												const size_t n_logical = static_cast<size_t>(nrows) * static_cast<size_t>(w0_);
												const size_t pix_off = static_cast<size_t>(y0) * static_cast<size_t>(w0_);
												decodeTiffStripFused(
													static_cast<const unsigned char*>(sbuf.ptr),
													n_logical, pix_off, w0_, h0_, tiff_fmt_,
													gain_ptr_, hot_, dst_ptrs[b], negate_, gain_f32_ptr_);
											}
											catch (...)
											{
												failed.store(true, std::memory_order_relaxed);
												#pragma omp critical(MovieStreamSession_tiff_exc)
												{
													if (!first_exc) first_exc = std::current_exception();
												}
											}
										}
									}
									if (first_exc) std::rethrow_exception(first_exc);
									break;
								}
							}

							const long chunk = std::max<long>(1, std::min<long>(32, total_tasks / std::max(1, 4 * nt)));
							std::atomic<bool> failed(false);
							std::exception_ptr first_exc = nullptr;

							#pragma omp parallel num_threads(nt) if(nt > 1)
							{
								MemTiffCursor cur{raw_bytes_->data(), static_cast<toff_t>(raw_bytes_->size()), 0};
								ScopedTiffHandle ftiff(openMemTiff(movieFn_, cur));
								ScopedTiffBuf sbuf;
								if (ftiff.t == NULL)
								{
									failed.store(true, std::memory_order_relaxed);
									#pragma omp critical(MovieStreamSession_tiff_exc)
									{
										if (!first_exc)
											first_exc = std::make_exception_ptr(
												RelionError("MovieStreamSession: TIFFClientOpen failed for " + movieFn_, __FILE__, __LINE__));
									}
								}
								else
								{
									try
									{
										sbuf.ensure(static_cast<size_t>(tiff_strip_bytes_));
									}
									catch (...)
									{
										failed.store(true, std::memory_order_relaxed);
										#pragma omp critical(MovieStreamSession_tiff_exc)
										{
											if (!first_exc) first_exc = std::current_exception();
										}
									}
									#pragma omp for schedule(dynamic, chunk)
									for (long task = 0; task < total_tasks; task++)
									{
										if (failed.load(std::memory_order_relaxed)) continue;
										try
										{
											const int b = static_cast<int>(task / static_cast<long>(tiff_nstrips_));
											const uint32_t strip = static_cast<uint32_t>(task % static_cast<long>(tiff_nstrips_));
											const int abs_f = frame0_ + f_start + b;
											const toff_t dir = tiff_dir_offsets_[abs_f];
											if (TIFFCurrentDirOffset(ftiff.t) != dir && TIFFSetSubDirectory(ftiff.t, dir) == 0)
												REPORT_ERROR("MovieStreamSession: TIFF seek failed in " + movieFn_);

											const long y0 = static_cast<long>(strip) * static_cast<long>(tiff_rows_per_strip_);
											const long nrows = std::min<long>(h0_ - y0, static_cast<long>(tiff_rows_per_strip_));
											const tmsize_t expect_bytes = static_cast<tmsize_t>(nrows * static_cast<long>(tiff_raw_w_) * static_cast<long>(raw_bps_bytes));
											const tmsize_t got = TIFFReadEncodedStrip(ftiff.t, strip, sbuf.ptr, expect_bytes);
											if (got != expect_bytes)
												REPORT_ERROR("Failed to read strip data from " + movieFn_);

											const size_t n_logical = static_cast<size_t>(nrows) * static_cast<size_t>(w0_);
											const size_t pix_off = static_cast<size_t>(y0) * static_cast<size_t>(w0_);
											decodeTiffStripFused(
												static_cast<const unsigned char*>(sbuf.ptr),
												n_logical, pix_off, w0_, h0_, tiff_fmt_,
												gain_ptr_, hot_, dst_ptrs[b], negate_, gain_f32_ptr_);
										}
										catch (...)
										{
											failed.store(true, std::memory_order_relaxed);
											#pragma omp critical(MovieStreamSession_tiff_exc)
											{
												if (!first_exc) first_exc = std::current_exception();
											}
										}
									}
								}
							}
							if (first_exc) std::rethrow_exception(first_exc);
							break;
						}

						const int nt = std::min(eff_threads, count);
						if (use_async_tiff)
						{
							const int active_nt = ensureMemTiffPool(nt, 0);
							if (active_nt >= 1)
							{
								std::atomic<bool> failed(false);
								std::exception_ptr first_exc = nullptr;
								#pragma omp parallel num_threads(active_nt) if(active_nt > 1)
								{
									const int tid = omp_get_thread_num();
									TIFF *ftiff = mem_tiff_handles_[tid]->t;
									ScopedTiffBuf &sbuf = *mem_tiff_sbufs_[tid];
									#pragma omp for schedule(dynamic, 1)
									for (int b = 0; b < count; b++)
									{
										if (failed.load(std::memory_order_relaxed)) continue;
										try
										{
											const int abs_f = frame0_ + f_start + b;
											if (TIFFSetSubDirectory(ftiff, tiff_dir_offsets_[abs_f]) == 0)
											{
												if (TIFFSetDirectory(ftiff, static_cast<tdir_t>(abs_f)) == 0)
													REPORT_ERROR("MovieStreamSession: TIFF seek failed in " + movieFn_);
											}
											decodeCurrentTiffDir(ftiff, sbuf, dst_ptrs[b]);
										}
										catch (...)
										{
											failed.store(true, std::memory_order_relaxed);
											#pragma omp critical(MovieStreamSession_tiff_exc)
											{
												if (!first_exc) first_exc = std::current_exception();
											}
										}
									}
								}
								if (first_exc) std::rethrow_exception(first_exc);
								break;
							}
						}

						std::atomic<bool> failed(false);
						std::exception_ptr first_exc = nullptr;

						#pragma omp parallel num_threads(nt) if(nt > 1)
						{
							MemTiffCursor cur{raw_bytes_->data(), static_cast<toff_t>(raw_bytes_->size()), 0};
							ScopedTiffHandle ftiff(openMemTiff(movieFn_, cur));
							ScopedTiffBuf sbuf;

							if (ftiff.t == NULL)
							{
								failed.store(true, std::memory_order_relaxed);
								#pragma omp critical(MovieStreamSession_tiff_exc)
								{
									if (!first_exc)
										first_exc = std::make_exception_ptr(
											RelionError("MovieStreamSession: TIFFClientOpen failed for " + movieFn_, __FILE__, __LINE__));
								}
							}
							else
							{
								#pragma omp for schedule(dynamic, 1)
								for (int b = 0; b < count; b++)
								{
									if (failed.load(std::memory_order_relaxed)) continue;
									try
									{
										const int abs_f = frame0_ + f_start + b;
										if (TIFFSetSubDirectory(ftiff.t, tiff_dir_offsets_[abs_f]) == 0)
										{
											if (TIFFSetDirectory(ftiff.t, static_cast<tdir_t>(abs_f)) == 0)
												REPORT_ERROR("MovieStreamSession: TIFF seek failed in " + movieFn_);
										}
										decodeCurrentTiffDir(ftiff.t, sbuf, dst_ptrs[b]);
									}
									catch (...)
									{
										failed.store(true, std::memory_order_relaxed);
										#pragma omp critical(MovieStreamSession_tiff_exc)
										{
											if (!first_exc) first_exc = std::current_exception();
										}
									}
								}
							}
						}
						if (first_exc) std::rethrow_exception(first_exc);
						break;
					}

					case Kind::TIFF_DISK_SEQ:
					{
						// Strip-parallel multi-handle disk decode for uniform stripped uint8/uint16
						// LZW/DEFLATE/NONE TIFFs (uses tiny per-thread strip buffers even under --sbs!).
						if (tiff_uniform_strips_ && eff_threads > 1 && tiff_nstrips_ >= 2
						    && (tiff_fmt_ == TiffPixelFormat::UChar8 || tiff_fmt_ == TiffPixelFormat::UShort16))
						{
							const long total_tasks = static_cast<long>(count) * static_cast<long>(tiff_nstrips_);
							const int nt = static_cast<int>(std::min<long>(eff_threads, total_tasks));
							while (static_cast<int>(disk_tiff_handles_.size()) < nt)
							{
								TIFF *h = TIFFOpen(tiff_clean_path_.c_str(), "r");
								if (h == NULL) break;
								disk_tiff_handles_.emplace_back(new ScopedTiffHandle(h));
								disk_tiff_sbufs_.emplace_back(new ScopedTiffBuf());
								disk_tiff_sbufs_.back()->ensure(static_cast<size_t>(tiff_strip_bytes_));
							}
							const int active_nt = std::min(nt, static_cast<int>(disk_tiff_handles_.size()));
							if (active_nt >= 2)
							{
								const long chunk = std::max<long>(1, std::min<long>(32, total_tasks / std::max(1, 4 * active_nt)));
								const size_t raw_bps_bytes = static_cast<size_t>(tiff_bps_ / 8);
								std::atomic<bool> failed(false);
								std::exception_ptr first_exc = nullptr;

								#pragma omp parallel num_threads(active_nt)
								{
									const int tid = omp_get_thread_num();
									TIFF *ftiff = disk_tiff_handles_[tid]->t;
									ScopedTiffBuf &sbuf = *disk_tiff_sbufs_[tid];

									#pragma omp for schedule(dynamic, chunk)
									for (long task = 0; task < total_tasks; task++)
									{
										if (failed.load(std::memory_order_relaxed)) continue;
										try
										{
											const int b = static_cast<int>(task / static_cast<long>(tiff_nstrips_));
											const uint32_t strip = static_cast<uint32_t>(task % static_cast<long>(tiff_nstrips_));
											const int abs_f = frame0_ + f_start + b;
											const toff_t dir = tiff_dir_offsets_[abs_f];
											if (TIFFCurrentDirOffset(ftiff) != dir && TIFFSetSubDirectory(ftiff, dir) == 0)
												REPORT_ERROR("MovieStreamSession: TIFF seek failed in " + movieFn_);

											const long y0 = static_cast<long>(strip) * static_cast<long>(tiff_rows_per_strip_);
											const long nrows = std::min<long>(h0_ - y0, static_cast<long>(tiff_rows_per_strip_));
											const tmsize_t expect_bytes = static_cast<tmsize_t>(nrows * static_cast<long>(tiff_raw_w_) * static_cast<long>(raw_bps_bytes));
											const tmsize_t got = TIFFReadEncodedStrip(ftiff, strip, sbuf.ptr, expect_bytes);
											if (got != expect_bytes)
												REPORT_ERROR("Failed to read strip data from " + movieFn_);

											const size_t n_logical = static_cast<size_t>(nrows) * static_cast<size_t>(w0_);
											const size_t pix_off = static_cast<size_t>(y0) * static_cast<size_t>(w0_);
											decodeTiffStripFused(
												static_cast<const unsigned char*>(sbuf.ptr),
												n_logical, pix_off, w0_, h0_, tiff_fmt_,
												gain_ptr_, hot_, dst_ptrs[b], negate_, gain_f32_ptr_);
										}
										catch (...)
										{
											failed.store(true, std::memory_order_relaxed);
											#pragma omp critical(MovieStreamSession_tiff_exc)
											{
												if (!first_exc) first_exc = std::current_exception();
											}
										}
									}
								}
								if (first_exc) std::rethrow_exception(first_exc);
								break;
							}
						}

						for (int b = 0; b < count; b++)
						{
							const int abs_f = frame0_ + f_start + b;
							if (disk_tiff_cur_frame_ != abs_f)
							{
								if (abs_f == disk_tiff_cur_frame_ + 1 && disk_tiff_cur_frame_ >= 0)
								{
									if (TIFFReadDirectory(disk_tiff_.t) == 0)
										REPORT_ERROR("MovieStreamSession: unexpected EOF in TIFF " + movieFn_);
								}
								else if (abs_f < static_cast<int>(tiff_dir_offsets_.size()))
								{
									if (TIFFSetSubDirectory(disk_tiff_.t, tiff_dir_offsets_[abs_f]) == 0)
									{
										if (TIFFSetDirectory(disk_tiff_.t, static_cast<tdir_t>(abs_f)) == 0)
											REPORT_ERROR("MovieStreamSession: TIFFSetDirectory failed in " + movieFn_);
									}
								}
								else
								{
									if (TIFFSetDirectory(disk_tiff_.t, static_cast<tdir_t>(abs_f)) == 0)
										REPORT_ERROR("MovieStreamSession: TIFFSetDirectory failed in " + movieFn_);
								}
								disk_tiff_cur_frame_ = abs_f;
							}
							decodeCurrentTiffDir(disk_tiff_.t, disk_sbuf_, dst_ptrs[b]);
						}
						break;
					}

					case Kind::EER:
					{
						auto renderOneEer = [&](int b, int inner_gain_threads)
						{
							const int f_rel = f_start + b;
							MultidimArray<float> tmp;
							eer_renderer_->renderFrames(
								(frame0_ + f_rel) * eer_grouping_ + 1,
								(frame0_ + f_rel + 1) * eer_grouping_,
								tmp);
							const float *src = MULTIDIM_ARRAY(tmp);
							float *dst = dst_ptrs[b];
							const bool useGainD = (gain_ptr_ != NULL);
							const bool useGainF = (gain_f32_ptr_ != NULL);
							if (!negate_ && !useGainD)
							{
								if (useGainF)
								{
									const float *g = gain_f32_ptr_;
									#pragma omp parallel for schedule(static) num_threads(inner_gain_threads) if(inner_gain_threads > 1)
									for (size_t i = 0; i < npix; i++)
										dst[i] = src[i] * g[i];
								}
								else
								{
									std::memcpy(dst, src, npix * sizeof(float));
								}
							}
							else
							{
								const RFLOAT sign = negate_ ? static_cast<RFLOAT>(-1.0) : static_cast<RFLOAT>(1.0);
								#pragma omp parallel for schedule(static) num_threads(inner_gain_threads) if(inner_gain_threads > 1)
								for (size_t i = 0; i < npix; i++)
								{
									const RFLOAT val = static_cast<RFLOAT>(src[i]);
									const RFLOAT g = useGainD ? gain_ptr_[i] : (useGainF ? static_cast<RFLOAT>(gain_f32_ptr_[i]) : static_cast<RFLOAT>(1.0));
									dst[i] = static_cast<float>((sign * g) * val);
								}
							}
						};

						int b0 = 0;
						if (!eer_eager_loaded_)
						{
							// Trigger lazyReadFrames() eagerly ONCE on main thread before spawning OpenMP!
							renderOneEer(0, eff_threads);
							eer_eager_loaded_ = true;
							b0 = 1;
						}

						const int rem = count - b0;
						if (rem == 1)
						{
							renderOneEer(b0, eff_threads);
						}
						else if (rem > 1)
						{
							const int nt = std::min(eff_threads, rem);
							std::atomic<bool> failed(false);
							std::exception_ptr first_exc = nullptr;

							#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
							for (int b = b0; b < count; b++)
							{
								if (failed.load(std::memory_order_relaxed)) continue;
								try
								{
									renderOneEer(b, 1);
								}
								catch (...)
								{
									failed.store(true, std::memory_order_relaxed);
									#pragma omp critical(MovieStreamSession_eer_exc)
									{
										if (!first_exc) first_exc = std::current_exception();
									}
								}
							}
							if (first_exc) std::rethrow_exception(first_exc);
						}
						break;
					}

					case Kind::MRC_FAST:
					{
						if (raw_bytes_ && count > 1 && eff_threads > 1)
						{
							const int nt = std::min(eff_threads, count);
							#pragma omp parallel for schedule(static) num_threads(nt)
							for (int b = 0; b < count; b++)
							{
								const int abs_f = frame0_ + f_start + b;
								const uint64_t off = mrc_meta_.data_offset
									+ static_cast<uint64_t>(abs_f) * static_cast<uint64_t>(mrc_meta_.slice_bytes);
								const uint8_t *raw_ptr = raw_bytes_->data() + off;
								MrcsFastReader::decodeSlice<float>(raw_ptr, npix, mrc_meta_.mode, mrc_meta_.swap, dst_ptrs[b]);
								applyGainHotNegate(dst_ptrs[b], npix, 1);
							}
						}
						else
						{
							for (int b = 0; b < count; b++)
							{
								const int abs_f = frame0_ + f_start + b;
								const uint64_t off = mrc_meta_.data_offset
									+ static_cast<uint64_t>(abs_f) * static_cast<uint64_t>(mrc_meta_.slice_bytes);
								const uint8_t *raw_ptr = NULL;
								if (raw_bytes_)
								{
									raw_ptr = raw_bytes_->data() + off;
								}
								else
								{
									if (mrc_slice_buf_.size() < mrc_meta_.slice_bytes)
										mrc_slice_buf_.resize(mrc_meta_.slice_bytes);
									if (!MrcsFastReader::preadFull(mrc_fd_, mrc_slice_buf_.data(), mrc_meta_.slice_bytes, static_cast<off_t>(off)))
										REPORT_ERROR("MovieStreamSession: pread failed on " + movieFn_);
									raw_ptr = mrc_slice_buf_.data();
								}

								MrcsFastReader::decodeSlice<float>(raw_ptr, npix, mrc_meta_.mode, mrc_meta_.swap, dst_ptrs[b]);
								applyGainHotNegate(dst_ptrs[b], npix, eff_threads);
							}
						}
						break;
					}

					case Kind::COMPRESSED_MRC:
					{
						for (int b = 0; b < count; b++)
						{
							const int abs_f = frame0_ + f_start + b;
							Image<float> frame_img;
							comp_reader_->readFrameInto(frame_img, static_cast<size_t>(abs_f));
							std::memcpy(dst_ptrs[b], MULTIDIM_ARRAY(frame_img.data), npix * sizeof(float));
							applyGainHotNegate(dst_ptrs[b], npix, eff_threads);
						}
						break;
					}

					case Kind::FALLBACK:
					{
						for (int b = 0; b < count; b++)
						{
							const int abs_f = frame0_ + f_start + b;
							Image<float> frame_img;
							frame_img.read(movieFn_, true, abs_f, false, true);
							std::memcpy(dst_ptrs[b], MULTIDIM_ARRAY(frame_img.data), npix * sizeof(float));
							applyGainHotNegate(dst_ptrs[b], npix, eff_threads);
						}
						break;
					}

					default:
						REPORT_ERROR("MovieStreamSession::readBatch called before openHeader.");
				}

				// Serial deterministic defect fill per frame (zero rnd_gaus race!)
				if (defect_plan_.has_any_defect)
				{
					for (int b = 0; b < count; b++)
					{
						fixDefectsFast(dst_ptrs[b], defect_plan_, defect_mask_ptr_, eff_threads);
					}
				}
			}

			// Decode frames [f_start, f_start + count) (relative to frame0_) into batch_frames[0..count-1]
			void readBatch(int f_start, int count, std::vector<std::vector<float>> &batch_frames, int override_threads = -1)
			{
				if (count <= 0) return;
				const size_t npix = static_cast<size_t>(w0_) * static_cast<size_t>(h0_);
				if (static_cast<int>(batch_frames.size()) < count)
					batch_frames.resize(count);
				std::vector<float*> ptrs(count);
				for (int b = 0; b < count; b++)
				{
					if (batch_frames[b].size() != npix)
						batch_frames[b].resize(npix);
					ptrs[b] = batch_frames[b].data();
				}
				readBatchInto(f_start, count, ptrs.data(), override_threads);
			}

			// Extract reusable random-access handle for alternating --B_parts > 0 mode
			// (NEVER exports CompressedMRCReader).
			bool exportReusablePayload(ReusableMoviePayload &out) const
			{
				out.clear();
				if (kind_ == Kind::TIFF_IN_MEM && raw_bytes_)
				{
					out.movieFn = movieFn_;
					out.isTiff = true;
					out.frame0 = frame0_;
					out.fc = fc_;
					out.raw_bytes = raw_bytes_;
					out.tiff_dir_offsets = tiff_dir_offsets_;
					out.tiff_uniform_strips_checked = true;
					out.tiff_uniform_strips_val = tiff_uniform_strips_;
					return true;
				}
				if (kind_ == Kind::EER && eer_renderer_)
				{
					out.movieFn = movieFn_;
					out.isEER = true;
					out.eer_upsampling = eer_upsampling_;
					out.eer_grouping = eer_grouping_;
					out.frame0 = frame0_;
					out.fc = fc_;
					out.eer_renderer = eer_renderer_;
					out.eer_frames_loaded = eer_eager_loaded_;
					return true;
				}
				if (kind_ == Kind::MRC_FAST && raw_bytes_)
				{
					out.movieFn = movieFn_;
					out.isMrc = true;
					out.frame0 = frame0_;
					out.fc = fc_;
					out.raw_bytes = raw_bytes_;
					return true;
				}
				return false;
			}

			long int getWidth() const { return w0_; }
			long int getHeight() const { return h0_; }
			int getTotalFrames() const { return total_frames_; }
			int getNumFrames() const { return fc_; }
			int getBatchSize() const { return batch_size_; }
			Kind getKind() const { return kind_; }
			EERRenderer* getEerRenderer() const { return eer_renderer_.get(); }

		private:
			void applyGainHotNegate(float *dst, size_t npix, int nt) const
			{
				const bool useGainD = (gain_ptr_ != NULL);
				const bool useGainF = (gain_f32_ptr_ != NULL);
				const bool doHot = (hot_ > 0.0);
				if (!negate_ && !doHot && !useGainD)
				{
					if (!useGainF) return;
					const float *g = gain_f32_ptr_;
					#pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
					for (size_t i = 0; i < npix; i++)
						dst[i] *= g[i];
					return;
				}
				const RFLOAT sign = negate_ ? static_cast<RFLOAT>(-1.0) : static_cast<RFLOAT>(1.0);
				#pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1)
				for (size_t i = 0; i < npix; i++)
				{
					RFLOAT v = static_cast<RFLOAT>(dst[i]);
					if (doHot && v > hot_) v = hot_;
					const RFLOAT g = useGainD ? gain_ptr_[i] : (useGainF ? static_cast<RFLOAT>(gain_f32_ptr_[i]) : static_cast<RFLOAT>(1.0));
					dst[i] = static_cast<float>((sign * g) * v);
				}
			}

			void computeBatchSize()
			{
				const uint64_t frame_bytes = static_cast<uint64_t>(std::max<long int>(1, w0_))
				                           * static_cast<uint64_t>(std::max<long int>(1, h0_))
				                           * sizeof(float);
				if (saveMem_ || fc_ <= 1)
				{
					batch_size_ = 1;
				}
				else if (kind_ == Kind::TIFF_IN_MEM || kind_ == Kind::EER)
				{
					const uint64_t avail_ram = getPerRankAvailableRamBytes(local_mpi_ranks_);
					const uint64_t budget = std::min<uint64_t>(
						4ULL << 30, static_cast<uint64_t>(avail_ram * 0.15));
					const int b = static_cast<int>(budget / std::max<uint64_t>(1ULL, frame_bytes));
					batch_size_ = std::max(1, std::min(b, std::min(num_threads_, fc_)));
				}
				else
				{
					batch_size_ = 1;
				}
			}

			static bool parseMrcHeaderFromBuf(const unsigned char *buf, size_t len, MrcsFastReader::MrcsStackMeta &meta)
			{
				if (len < 1024) return false;
				int32_t words[56];
				std::memcpy(words, buf, sizeof(words));
				const bool swap = (std::abs(static_cast<int64_t>(words[3])) > 65535 || std::abs(static_cast<int64_t>(words[0])) > 65535);
				if (swap) MrcsFastReader::swap32InPlace(words, 56);
				const int32_t nx = words[0], ny = words[1], nz = words[2], mode = words[3], nsymbt = words[23];
				if (nx <= 0 || ny <= 0 || nz <= 0 || nsymbt < 0) return false;
				const size_t npix = static_cast<size_t>(nx) * static_cast<size_t>(ny);
				size_t slice_bytes = 0;
				switch (mode)
				{
					case 0:   slice_bytes = npix; break;
					case 1:   slice_bytes = npix * 2; break;
					case 2:   slice_bytes = npix * 4; break;
					case 6:   slice_bytes = npix * 2; break;
					case 12:  slice_bytes = npix * 2; break;
					case 101: if ((npix & 1u) != 0) return false; slice_bytes = npix / 2; break;
					default:  return false;
				}
				meta.nx = nx; meta.ny = ny; meta.nz = nz; meta.mode = mode;
				meta.data_offset = 1024ULL + static_cast<uint64_t>(nsymbt);
				meta.slice_bytes = slice_bytes;
				meta.swap = swap;
				return true;
			}

			Kind kind_ = Kind::NONE;
			std::string movieFn_;
			int frame0_ = 0, fc_ = 0, total_frames_ = 0;
			bool isEER_ = false, saveMem_ = false;
			int eer_upsampling_ = -1, eer_grouping_ = -1;
			int num_threads_ = 1;
			int local_mpi_ranks_ = 1;
			int batch_size_ = 1;
			long int w0_ = 0, h0_ = 0;

			// Corrections
			const RFLOAT *gain_ptr_ = NULL;
			const float *gain_f32_ptr_ = NULL;
			bool negate_ = true;
			const bool *defect_mask_ptr_ = NULL;
			DefectPlan defect_plan_;
			RFLOAT hot_ = -1.0;

			// TIFF state (declaration order guarantees mem_tiff_handles_ destroyed BEFORE mem_tiff_cursors_ & raw_bytes_)
			std::shared_ptr<std::vector<unsigned char>> raw_bytes_;
			std::vector<toff_t> tiff_dir_offsets_;
			std::vector<std::unique_ptr<MovieLoader::MemTiffCursor>> mem_tiff_cursors_;
			std::vector<std::unique_ptr<ScopedTiffHandle>> mem_tiff_handles_;
			std::vector<std::unique_ptr<ScopedTiffBuf>> mem_tiff_sbufs_;
			ScopedTiffHandle disk_tiff_;
			ScopedTiffBuf disk_sbuf_;
			std::vector<std::unique_ptr<ScopedTiffHandle>> disk_tiff_handles_;
			std::vector<std::unique_ptr<ScopedTiffBuf>> disk_tiff_sbufs_;
			std::string tiff_clean_path_;
			int disk_tiff_cur_frame_ = -1;
			uint32_t tiff_raw_w_ = 0, tiff_raw_h_ = 0;
			uint32_t tiff_rows_per_strip_ = 0, tiff_nstrips_ = 0;
			uint64_t tiff_strip_bytes_ = 0;
			bool tiff_uniform_strips_ = false;
			uint16_t tiff_bps_ = 0, tiff_sf_ = 0;
			TiffPixelFormat tiff_fmt_ = TiffPixelFormat::UChar8;

			// EER state
			std::shared_ptr<EERRenderer> eer_renderer_;
			bool eer_eager_loaded_ = false;

			// MRC state
			int mrc_fd_ = -1;
			MrcsFastReader::MrcsStackMeta mrc_meta_;
			std::vector<uint8_t> mrc_slice_buf_;

			// Compressed MRC state
			std::unique_ptr<CompressedMRCReader> comp_reader_;
		};

		template <typename T>
		static BufferedImage<T> readDense(
				std::string movieFn,
				const RawImage<RFLOAT>* gainRef,
				const RawImage<bool>* defectivePixels,
				int frame0,
				int numFrames,
				RFLOAT hot,
				int num_threads);

		template <typename T>
		static BufferedImage<T> readEER(
				std::string movieFn,
				const RawImage<RFLOAT>* gainRef,
				const RawImage<bool>* defectivePixels,
				int frame0,
				int numFrames,
				int eer_upsampling,
				int eer_grouping,
				int num_threads);

		template <typename T>
		static void fixDefects(
				RawImage<T>& muGraphFrame,
				const RawImage<bool>* defectivePixels,
				int num_threads, bool isEER);
};

template <typename T>
BufferedImage<T> MovieLoader::readDense(
			std::string movieFn,
			const RawImage<RFLOAT>* gainRef,
			const RawImage<bool>* defectivePixels,
			int frame0,
			int numFrames,
			RFLOAT hot,
			int num_threads)
{
	MovieStreamSession session;
	session.openHeader(movieFn, frame0, numFrames, false, -1, -1, false, num_threads);
	session.attachCorrections(gainRef, defectivePixels, NULL, hot);

	const long int w0 = session.getWidth();
	const long int h0 = session.getHeight();
	const size_t npix = static_cast<size_t>(w0) * static_cast<size_t>(h0);
	BufferedImage<T> out(w0, h0, numFrames);

	const int bsz = session.getBatchSize();
	std::vector<std::vector<float>> batch_frames;
	for (int f = 0; f < numFrames; f += bsz)
	{
		const int cnt = std::min(bsz, numFrames - f);
		session.readBatch(f, cnt, batch_frames);
		for (int b = 0; b < cnt; b++)
		{
			T *dst = out.getSliceRef(f + b).getData();
			if constexpr (std::is_same<T, float>::value)
			{
				std::memcpy(dst, batch_frames[b].data(), npix * sizeof(float));
			}
			else
			{
				for (size_t i = 0; i < npix; i++)
					dst[i] = static_cast<T>(batch_frames[b][i]);
			}
		}
	}

	return out;
}

template <typename T>
BufferedImage<T> MovieLoader::readEER(
		std::string movieFn,
		const RawImage<RFLOAT>* gainRef,
		const RawImage<bool>* defectivePixels,
		int frame0,
		int numFrames,
		int eer_upsampling,
		int eer_grouping,
		int num_threads)
{
	MovieStreamSession session;
	session.openHeader(movieFn, frame0, numFrames, true, eer_upsampling, eer_grouping, false, num_threads);
	session.attachCorrections(gainRef, defectivePixels, NULL, -1.0);

	const long int w0 = session.getWidth();
	const long int h0 = session.getHeight();
	const size_t npix = static_cast<size_t>(w0) * static_cast<size_t>(h0);
	BufferedImage<T> out(w0, h0, numFrames);

	const int bsz = session.getBatchSize();
	std::vector<std::vector<float>> batch_frames;
	for (int f = 0; f < numFrames; f += bsz)
	{
		const int cnt = std::min(bsz, numFrames - f);
		session.readBatch(f, cnt, batch_frames);
		for (int b = 0; b < cnt; b++)
		{
			T *dst = out.getSliceRef(f + b).getData();
			if constexpr (std::is_same<T, float>::value)
			{
				std::memcpy(dst, batch_frames[b].data(), npix * sizeof(float));
			}
			else
			{
				for (size_t i = 0; i < npix; i++)
					dst[i] = static_cast<T>(batch_frames[b][i]);
			}
		}
	}

	return out;
}

template <typename T>
void MovieLoader::fixDefects(
		RawImage<T>& muGraphFrame,
		const RawImage<bool>* defectivePixels,
		int num_threads, bool isEER)
{
	if (defectivePixels == NULL) return;
	DefectPlan plan = buildDefectPlan(defectivePixels, isEER);
	fixDefectsFast(muGraphFrame.getData(), plan, defectivePixels->getData(), num_threads);
}

#endif
