#ifndef CUDA_CUSTOM_ALLOCATOR_CUH_
#define CUDA_CUSTOM_ALLOCATOR_CUH_
// Hybrid dynamic grow-on-demand GPU slab allocator + pooled pinned host allocator.

#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_settings.h"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <signal.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <vector>
#include <thread>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#ifndef _WIN32
#include <sys/ipc.h>
#include <sys/shm.h>
#include <dlfcn.h>
#endif

#ifdef _CUDA_ENABLED
// H7-S7: Call per-thread-default-stream cudaEventRecord_ptsz from host .cpp TUs
// to avoid legacy default-stream context write-lock contention (adapted from genisvalentin/relion, GPLv2).
inline cudaError_t h7s7EventRecord(cudaEvent_t ev, cudaStream_t stream)
{
#ifndef _WIN32
	typedef cudaError_t (*Fn)(cudaEvent_t, cudaStream_t);
	static const Fn fn = []() -> Fn {
		const char *e = std::getenv("RELION_H7_S7_EVPTSZ");
		if (e != nullptr && e[0] == '0') return nullptr;
		return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "cudaEventRecord_ptsz"));
	}();
	return fn ? fn(ev, stream) : cudaEventRecord(ev, stream);
#else
	return cudaEventRecord(ev, stream);
#endif
}
#endif

#include "src/macros.h"
#include "src/error.h"
#include "src/parallel.h"

#ifdef CUSTOM_ALLOCATOR_MEMGUARD
#include "src/acc/cuda/shortcuts.cuh"
#include <execinfo.h>
#include <cxxabi.h>
#endif

#ifdef DUMP_CUSTOM_ALLOCATOR_ACTIVITY
#define CUSTOM_ALLOCATOR_REGION_NAME( name ) (fprintf(stderr, "\n%s", name))
#else
#define CUSTOM_ALLOCATOR_REGION_NAME( name ) //Do nothing
#endif


class CudaCustomAllocator
{

	typedef unsigned char BYTE;

	const static unsigned GUARD_SIZE = 4;
	const static BYTE GUARD_VALUE = 145;
	const static int ALLOC_RETRY = 500;
	const static size_t MAX_POOLED_EVENTS = 256;

	// 3-tier dynamic GPU slab pool thresholds
	const static size_t POOL_SMALL_MAX = ((size_t)4 << 20);    // < 4 MiB  -> splittable small slabs (16 -> 32 -> 64 MiB)
	const static size_t POOL_MED_MAX   = ((size_t)64 << 20);   // < 64 MiB -> splittable medium slabs (64 -> 128 MiB)
	const static size_t SMALL_SLAB_INIT = ((size_t)16 << 20);  // 16 MiB
	const static size_t SMALL_SLAB_MAX  = ((size_t)64 << 20);  // 64 MiB
	const static size_t MED_SLAB_INIT   = ((size_t)64 << 20);  // 64 MiB
	const static size_t MED_SLAB_MAX    = ((size_t)128 << 20); // 128 MiB
	const static size_t SLAB_MIN_GRAN   = ((size_t)4 << 20);   // 4 MiB minimum slab granularity when shrinking
	const static size_t DESPERATION_RESERVE = ((size_t)64 << 20); // 64 MiB absolute floor when !hardReserve

	// Pooled pinned host memory settings (power-of-2 buckets from 4 KiB to 16 MiB, capped at 256 MiB)
	const static size_t HOST_POOL_MIN_SHIFT = 12; // 4 KiB
	const static size_t HOST_POOL_MAX_SHIFT = 24; // 16 MiB
	const static size_t HOST_POOL_NUM_BUCKETS = (HOST_POOL_MAX_SHIFT - HOST_POOL_MIN_SHIFT + 1);
	const static size_t HOST_POOL_MAX_BLOCK = ((size_t)1 << HOST_POOL_MAX_SHIFT);
	const static size_t HOST_POOL_MAX_TOTAL = ((size_t)256 << 20); // 256 MiB

	enum PoolClass
	{
		POOL_STATIC = 0,
		POOL_SMALL  = 1,
		POOL_MED    = 2,
		POOL_HUGE   = 3
	};

	struct Slab;

	// Non-throwing RAII CUDA device guard (no-op when deviceId < 0 or already active)
	struct ScopedCudaDevice
	{
		int prevDev;
		bool switched;

		explicit ScopedCudaDevice(int targetDev) : prevDev(-1), switched(false)
		{
			if (targetDev < 0)
				return;
			cudaError_t e = cudaGetDevice(&prevDev);
			if (e != cudaSuccess)
			{
				cudaGetLastError();
				prevDev = -1;
				return;
			}
			if (prevDev != targetDev)
			{
				cudaError_t se = cudaSetDevice(targetDev);
				if (se == cudaSuccess)
					switched = true;
				else
					cudaGetLastError();
			}
		}

		~ScopedCudaDevice()
		{
			if (switched && prevDev >= 0)
			{
				if (cudaSetDevice(prevDev) != cudaSuccess)
					cudaGetLastError();
			}
		}
	};

	// Per-(uid, physical PCI bus ID) 64-byte shared-memory pressure counter for cross-process MPI GPU sharing.
	// Uses plain POD uint64_t + lock-free compiler atomics for well-defined cross-process synchronization.
	// Graceful no-op fallback if SysV IPC or lock-free 64-bit atomics are unavailable.
	class GpuPressureShm
	{
		struct ShmState
		{
			uint64_t pressureEpoch;
			uint8_t pad[56];
		};
		static_assert(sizeof(ShmState) == 64, "ShmState must fit in one 64-byte cache line");

		std::atomic<ShmState*> state_;

	public:
		GpuPressureShm() : state_(NULL) {}

		~GpuPressureShm()
		{
			detach();
		}

		void attach(int devId)
		{
			detach();
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			if (devId < 0)
				return;
			// Hash (uid, physical PCI bus ID) so CUDA_VISIBLE_DEVICES remapping maps to the exact same physical GPU
			uint32_t h = 2166136261u ^ (static_cast<uint32_t>(::getuid()) * 16777619u);
			char busId[32];
			std::memset(busId, 0, sizeof(busId));
			if (cudaDeviceGetPCIBusId(busId, (int)sizeof(busId), devId) == cudaSuccess && busId[0] != '\0')
			{
				for (size_t i = 0; i < sizeof(busId) && busId[i] != '\0'; i++)
				{
					unsigned char c = static_cast<unsigned char>(busId[i]);
					if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
					h ^= static_cast<uint32_t>(c);
					h *= 16777619u;
				}
			}
			else
			{
				cudaGetLastError();
				h ^= (0x5652414Du + static_cast<uint32_t>(devId));
				h *= 16777619u;
			}
			key_t key = static_cast<key_t>(h & 0x7FFFFFFFu);
			if (key == IPC_PRIVATE)
				key = 1;
			int shmid = ::shmget(key, sizeof(ShmState), IPC_CREAT | 0600);
			if (shmid < 0)
				return;
			void *addr = ::shmat(shmid, NULL, 0);
			if (addr == (void*)-1 || addr == NULL)
				return;
			state_.store(reinterpret_cast<ShmState*>(addr), std::memory_order_release);
#else
			(void)devId;
#endif
		}

		void detach()
		{
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			ShmState *s = state_.exchange(NULL, std::memory_order_acq_rel);
			if (s != NULL)
				::shmdt(reinterpret_cast<void*>(s));
#endif
		}

		inline uint64_t current() const
		{
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			ShmState *s = state_.load(std::memory_order_acquire);
			return (s != NULL) ? __atomic_load_n(&s->pressureEpoch, __ATOMIC_RELAXED) : 0ULL;
#else
			return 0ULL;
#endif
		}

		inline uint64_t bump()
		{
#if !defined(_WIN32) && defined(__ATOMIC_RELAXED) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
			ShmState *s = state_.load(std::memory_order_acquire);
			return (s != NULL) ? (__atomic_fetch_add(&s->pressureEpoch, 1ULL, __ATOMIC_RELAXED) + 1ULL) : 0ULL;
#else
			return 0ULL;
#endif
		}
	};

public:

	class Alloc
	{
		friend class CudaCustomAllocator;

	private:
		Alloc *prev, *next;
		Slab *ownerSlab;
		BYTE *ptr;
		size_t size;
		bool free;
		cudaEvent_t readyEvent; //Event record used for auto free
		bool freeWhenReady;
		bool inPendingList;
		cudaStream_t ownerStream;
		std::thread::id ownerThread;
		size_t h8cls;
		const void *h8tid;
		bool h8stale;


#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		BYTE *guardPtr;
		size_t guardCount;
		void *backtrace[20];
		size_t backtraceSize;
#endif

		Alloc():
			prev(NULL), next(NULL),
			ownerSlab(NULL),
			ptr(NULL),
			size(0),
			free(false),
			readyEvent(0),
			freeWhenReady(false),
			inPendingList(false),
			ownerStream(0),
			ownerThread(),
			h8cls(0),
			h8tid(NULL),
			h8stale(false)
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
			, guardPtr(NULL), guardCount(0), backtraceSize(0)
#endif
		{}

		~Alloc()
		{
			prev = NULL;
			next = NULL;
			ownerSlab = NULL;
			ptr = NULL;

			if (readyEvent != 0)
				DEBUG_HANDLE_ERROR(cudaEventDestroy(readyEvent));
		}

	public:
		inline
		BYTE *getPtr() { return ptr; }

		inline
		size_t getSize() { return size; }

		inline
		bool isFree() { return free; }

		inline
		cudaEvent_t getReadyEvent() { return readyEvent; }

		inline
		void markReadyEvent(cudaStream_t stream = 0)
		{
			if (readyEvent == 0)
				DEBUG_HANDLE_ERROR(cudaEventCreateWithFlags(&readyEvent, cudaEventDisableTiming));
			DEBUG_HANDLE_ERROR(cudaEventRecord(readyEvent, stream));
			ownerStream = stream;
			ownerThread = std::this_thread::get_id();
		}

		inline
		void doFreeWhenReady() { freeWhenReady = true; }
	};

	static inline bool useStaticAllocatorEnv()
	{
		const char *v = std::getenv("RELION_STATIC_GPU_ALLOC");
		if (v == NULL || v[0] == '\0')
			return false;
		std::string s(v);
		for (size_t i = 0; i < s.size(); i++)
		{
			if (s[i] >= 'A' && s[i] <= 'Z')
				s[i] = static_cast<char>(s[i] - 'A' + 'a');
		}
		return (s == "1" || s == "true" || s == "yes" || s == "on");
	}

private:

	struct Slab
	{
		BYTE *base;
		size_t totalBytes;
		Alloc *first;
		PoolClass poolClass;
		size_t activeAllocs;
		size_t freeBytes;
		uint64_t lastUsedEpoch;

		Slab() :
			base(NULL), totalBytes(0), first(NULL),
			poolClass(POOL_STATIC), activeAllocs(0), freeBytes(0), lastUsedEpoch(0)
		{}
	};

	struct HostPendingFree
	{
		void *ptr;
		size_t bucketIdx;
		cudaEvent_t ev;
	};

	Alloc *first;              // Used in MODE_UNCACHED (cache == false)
	std::vector<Slab*> slabs;  // Used in MODE_STATIC_SLAB & MODE_DYNAMIC_POOL (cache == true)
	size_t totalSize;
	size_t i103PeakSize = 0; // I103: largest totalSize seen (dynamic pool), for the RELION_MULTIBODY_HOST_MEM_LOG I103_VRAM line
	size_t alignmentSize;

	bool cache;
	std::atomic<bool> dynamicMode;
	std::atomic<int> deviceId;
	size_t softBudgetBytes;
	size_t reserveBytes;
	size_t hardFloorBytes;
	int deviceShares;
	bool hardReserve;
	std::atomic<size_t> initFreeBytes;
	std::atomic<int> threadHint;
	std::atomic<size_t> h8TcEffectiveCap;
	size_t smallSlabCount;
	size_t medSlabCount;
	uint64_t allocEpoch;

	GpuPressureShm pressureShm;
	std::atomic<uint64_t> localSeenPressureEpoch;

	// Lock ordering invariant: growMutex MUST ALWAYS be acquired BEFORE mutex.
	// hostMutex is strictly independent and never nested with growMutex or mutex.
	omp_lock_t growMutex;
	omp_lock_t mutex;
	std::vector<Alloc*> pendingFrees;
	std::vector<cudaEvent_t> eventPool;
	std::vector<cudaEvent_t> deferredEvents;
	int syncingWaiters;

	// Separate lock and pools for pinned host memory (NEVER recycled until cudaEventQuery == cudaSuccess)
	omp_lock_t hostMutex;
	std::vector<void*> hostFreeBuckets[HOST_POOL_NUM_BUCKETS];
	std::vector<HostPendingFree> hostPendingFrees;
	std::vector<cudaEvent_t> hostEventPool;
	size_t hostPoolBytes;

	// H8 lazy pending-free polling + H8-S2 per-thread lock-free stream-ordered cache
	// layered on top of Neon's dynamic 3-tier slab pool + GpuPressureShm.
	bool h8Lazy;
	unsigned h8PollEvery;
	size_t h8Calls;
	std::atomic<unsigned long long> h8gen;
	std::atomic<unsigned> h8flushEpoch;

	static inline std::mutex &_h8GlobalRegMutex()
	{
		static std::mutex m;
		return m;
	}

	struct H8TCEntry
	{
		Alloc *a;
		cudaStream_t stream;
		size_t cls;
	};
	struct H8TCache
	{
		std::atomic<CudaCustomAllocator*> owner;
		unsigned long long gen;
		unsigned flushSeen;
		uint64_t pressureSeen;
		size_t bytes;
		std::vector<H8TCEntry> v;
		H8TCache() : owner(NULL), gen(0), flushSeen(0), pressureSeen(0), bytes(0) {}
		~H8TCache()
		{
			std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
			CudaCustomAllocator *o = owner.load(std::memory_order_acquire);
			if (o != NULL)
			{
				o->_h8DetachLocked(*this);
				owner.store(NULL, std::memory_order_release);
			}
			else
			{
				v.clear();
				bytes = 0;
			}
		}
	};
	std::vector<H8TCache*> h8RegisteredCaches;

	// Caller holds _h8GlobalRegMutex() and NEITHER growMutex NOR mutex.
	void _h8ReturnEntriesLocked(std::vector<H8TCEntry> &entries, unsigned long long entryGen)
	{
		if (entries.empty())
			return;
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (entryGen != myGen)
		{
			entries.clear();
			return;
		}
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		{
			Lock ml(&mutex);
			if (h8gen.load(std::memory_order_relaxed) == myGen)
			{
				for (size_t i = 0; i < entries.size(); i++)
				{
					Alloc *a = entries[i].a;
					if (a == NULL || a->free) continue;
					if (a->readyEvent == 0 || a->h8stale)
					{
						if (a->readyEvent == 0)
							a->readyEvent = _acquireEvent();
						DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, entries[i].stream));
						a->h8stale = false;
					}
					a->ownerStream = entries[i].stream;
					a->ownerThread = std::this_thread::get_id();
					a->freeWhenReady = true;
					if (!a->inPendingList)
					{
						a->inPendingList = true;
						pendingFrees.push_back(a);
					}
				}
			}
		}
		entries.clear();
	}

	// Caller holds _h8GlobalRegMutex() and NEITHER growMutex NOR mutex.
	void _h8DetachLocked(H8TCache &tc)
	{
		_h8ReturnEntriesLocked(tc.v, tc.gen);
		tc.bytes = 0;
		for (size_t i = 0; i < h8RegisteredCaches.size(); i++)
		{
			if (h8RegisteredCaches[i] == &tc)
			{
				h8RegisteredCaches[i] = h8RegisteredCaches.back();
				h8RegisteredCaches.pop_back();
				break;
			}
		}
	}

	void _h8BindOwner(H8TCache &tc)
	{
		std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
		CudaCustomAllocator *prev = tc.owner.load(std::memory_order_acquire);
		if (prev != this)
		{
			if (prev != NULL)
			{
				prev->_h8DetachLocked(tc);
				tc.owner.store(NULL, std::memory_order_release);
			}
			else
			{
				// Previous owner was destroyed; discard stale entries safely on owning thread
				tc.v.clear();
				tc.bytes = 0;
			}
			tc.owner.store(this, std::memory_order_release);
			h8RegisteredCaches.push_back(&tc);
		}
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (tc.gen != myGen)
		{
			tc.v.clear();
			tc.bytes = 0;
			tc.gen = myGen;
			tc.flushSeen = h8flushEpoch.load(std::memory_order_relaxed);
			tc.pressureSeen = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
		}
	}

	static inline unsigned long long _nextH8Gen()
	{
		static std::atomic<unsigned long long> g{1};
		return g.fetch_add(1, std::memory_order_relaxed);
	}

	static inline bool _h8TcEnabled()
	{
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		return false;
#else
		static const bool on = [] {
			const char *e = std::getenv("RELION_H8_TCACHE");
			return !(e != nullptr && e[0] == '0');
		}();
		return on;
#endif
	}

	static inline bool _h8TcEnvExplicit()
	{
		static const bool hasEnv = [] {
			const char *e = std::getenv("RELION_H8_TCACHE_MB");
			return (e != nullptr && *e != '\0');
		}();
		return hasEnv;
	}

	static inline size_t _h8TcMaxBytes()
	{
		static const size_t cap = [] {
			const char *e = std::getenv("RELION_H8_TCACHE_MB");
			long mb = (e && *e) ? std::atol(e) : 32L;
			if (mb < 0) mb = 0;
			return (size_t)mb << 20;
		}();
		return cap;
	}

	static inline size_t _computeH8TcCap(size_t perRankFree, int shares = 1)
	{
		if (_h8TcEnvExplicit())
			return _h8TcMaxBytes();
		const size_t tier1AvailFloor = (shares > 1) ? ((size_t)3072 << 20) : ((size_t)4096 << 20);
		const size_t tier2AvailFloor = (shares > 1) ? ((size_t)1536 << 20) : ((size_t)2048 << 20);
		if (perRankFree >= tier1AvailFloor)
			return (size_t)32 << 20;
		if (perRankFree >= tier2AvailFloor)
			return (size_t)8 << 20;
		return 0;
	}

	inline size_t _h8TcMaxBlock() const
	{
		static const size_t envCap = [] {
			const char *e = std::getenv("RELION_H8_TCACHE_MAXBLOCK_MB");
			long mb = (e && *e) ? std::atol(e) : 4L;
			if (mb < 0) mb = 0;
			return (size_t)mb << 20;
		}();
		const size_t smallCap = (POOL_SMALL_MAX > alignmentSize) ? (POOL_SMALL_MAX - alignmentSize) : alignmentSize;
		return std::min(envCap, smallCap);
	}

	inline size_t _h8ClassSize(size_t requested) const
	{
		size_t s = _alignUp(requested > 0 ? requested : alignmentSize, alignmentSize);
		if (s <= 8192)
			return s;
		int msb = 63 - __builtin_clzll((unsigned long long)s);
		size_t step = (size_t)1 << std::max(0, msb - 2);
		if (step < alignmentSize) step = alignmentSize;
		return _alignUp(s, step);
	}

	static inline bool _sameStream(cudaStream_t a, cudaStream_t b)
	{
		return (a == b) || (_isPerThreadStream(a) && _isPerThreadStream(b));
	}

	static inline H8TCache &_h8Mine()
	{
		static thread_local H8TCache tc;
		return tc;
	}

	static inline const void *_h8ThreadToken()
	{
		return (const void *)&_h8Mine();
	}

	// Flush calling thread's cached blocks back to pendingFrees.
	// LOCK CONTRACT: Caller MUST hold NEITHER growMutex NOR mutex.
	void _h8FlushMine(H8TCache &tc)
	{
		if (tc.owner.load(std::memory_order_acquire) != this)
		{
			_h8BindOwner(tc);
			return;
		}
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (tc.gen != myGen)
		{
			tc.v.clear();
			tc.bytes = 0;
			tc.gen = myGen;
			tc.flushSeen = h8flushEpoch.load(std::memory_order_relaxed);
			tc.pressureSeen = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
			return;
		}
		if (tc.v.empty())
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		{
			Lock ml(&mutex);
			if (h8gen.load(std::memory_order_relaxed) == myGen)
			{
				for (size_t i = 0; i < tc.v.size(); i++)
				{
					Alloc *a = tc.v[i].a;
					if (a == NULL || a->free) continue;
					if (a->readyEvent == 0 || a->h8stale)
					{
						if (a->readyEvent == 0)
							a->readyEvent = _acquireEvent();
						DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, tc.v[i].stream));
						a->h8stale = false;
					}
					a->ownerStream = tc.v[i].stream;
					a->ownerThread = std::this_thread::get_id();
					a->freeWhenReady = true;
					if (!a->inPendingList)
					{
						a->inPendingList = true;
						pendingFrees.push_back(a);
					}
				}
			}
		}
		tc.v.clear();
		tc.bytes = 0;
	}

	inline void _h8CheckFlush(H8TCache &tc)
	{
		if (tc.owner.load(std::memory_order_acquire) != this)
		{
			_h8BindOwner(tc);
			return;
		}
		const unsigned long long myGen = h8gen.load(std::memory_order_acquire);
		if (tc.gen != myGen)
		{
			tc.v.clear();
			tc.bytes = 0;
			tc.gen = myGen;
			tc.flushSeen = h8flushEpoch.load(std::memory_order_relaxed);
			tc.pressureSeen = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
			return;
		}
		const unsigned fe = h8flushEpoch.load(std::memory_order_relaxed);
		const uint64_t pe = dynamicMode.load(std::memory_order_relaxed) ? pressureShm.current() : 0ULL;
		if (fe != tc.flushSeen || pe != tc.pressureSeen)
		{
			_h8FlushMine(tc);
			tc.flushSeen = fe;
			tc.pressureSeen = pe;
		}
	}

	static inline size_t _alignUp(size_t val, size_t gran)
	{
		if (gran == 0)
			return val;
		return ((val + gran - 1) / gran) * gran;
	}

	// Half-power-of-2 buckets for Pool 3 huge standalone blocks (>= 64 MiB):
	// 64, 96, 128, 192, 256, 384, 512, 768, 1024 MiB, ...
	static inline size_t _roundUpHugeBucket(size_t size)
	{
		if (size <= POOL_MED_MAX)
			return POOL_MED_MAX;
		size_t lo = POOL_MED_MAX;
		while (lo < size && lo <= (SIZE_MAX >> 1))
			lo <<= 1;
		if (lo < size)
			return size;
		// Check midpoint 0.75 * lo (= 1.5 * (lo/2))
		const size_t half = lo >> 1;
		const size_t mid = half + (half >> 1);
		if (size <= mid)
			return mid;
		return lo;
	}

	static inline bool _isPerThreadStream(cudaStream_t s)
	{
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
		return (s == (cudaStream_t)0 || s == cudaStreamPerThread);
#else
		return (s == cudaStreamPerThread);
#endif
	}

	static inline bool _sameStreamAndThread(cudaStream_t aStream, std::thread::id aThread,
	                                        cudaStream_t bStream, std::thread::id bThread)
	{
		if (aThread != bThread)
			return false;
		if (_isPerThreadStream(bStream))
			return _isPerThreadStream(aStream);
		return (aStream == bStream);
	}

	cudaEvent_t _acquireEvent()
	{
		if (!eventPool.empty())
		{
			cudaEvent_t ev = eventPool.back();
			eventPool.pop_back();
			return ev;
		}
		cudaEvent_t ev = 0;
		DEBUG_HANDLE_ERROR(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
		return ev;
	}

	void _releaseEvent(cudaEvent_t ev)
	{
		if (ev == 0)
			return;
		if (syncingWaiters > 0)
		{
			// Do not hand this event back to active recorders while another thread may be in cudaEventSynchronize(ev)
			deferredEvents.push_back(ev);
			return;
		}
		if (eventPool.size() < MAX_POOLED_EVENTS)
			eventPool.push_back(ev);
		else
			DEBUG_HANDLE_ERROR(cudaEventDestroy(ev));
	}

	void _drainDeferredEvents()
	{
		while (!deferredEvents.empty())
		{
			cudaEvent_t ev = deferredEvents.back();
			deferredEvents.pop_back();
			if (eventPool.size() < MAX_POOLED_EVENTS)
				eventPool.push_back(ev);
			else
				DEBUG_HANDLE_ERROR(cudaEventDestroy(ev));
		}
	}

	void _removeFromPending(Alloc *a)
	{
		if (!a->inPendingList)
			return;
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			if (pendingFrees[i] == a)
			{
				pendingFrees[i] = pendingFrees.back();
				pendingFrees.pop_back();
				break;
			}
		}
		a->inPendingList = false;
	}

	inline PoolClass _poolClassForSize(size_t size) const
	{
		if (!dynamicMode)
			return POOL_STATIC;
		if (size < POOL_SMALL_MAX)
			return POOL_SMALL;
		if (size < POOL_MED_MAX)
			return POOL_MED;
		return POOL_HUGE;
	}

	// Best-fit free search within matching pool tier (caller holds mutex)
	Alloc *_findBestFitFree(size_t size)
	{
		const PoolClass targetClass = _poolClassForSize(size);
		Alloc *best = NULL;
		size_t bestSize = (size_t)-1;

		if (targetClass == POOL_HUGE)
		{
			// Standalone huge block: wide reuse up to 2.5x to prevent oscillation thrashing
			const size_t maxReuse = (size <= SIZE_MAX / 5) ? ((size * 5) / 2) : SIZE_MAX;
			for (size_t s = 0; s < slabs.size(); s++)
			{
				Slab *slab = slabs[s];
				if (slab->poolClass != POOL_HUGE || slab->activeAllocs != 0)
					continue;
				Alloc *a = slab->first;
				if (a != NULL && a->free && a->size >= size && a->size <= maxReuse && a->size < bestSize)
				{
					best = a;
					bestSize = a->size;
					if (bestSize == size)
						return best;
				}
			}
			return best;
		}

		for (size_t s = 0; s < slabs.size(); s++)
		{
			Slab *slab = slabs[s];
			if (slab->poolClass != targetClass || slab->freeBytes < size)
				continue;
			Alloc *a = slab->first;
			while (a != NULL)
			{
				if (a->free && a->size >= size && a->size < bestSize)
				{
					best = a;
					bestSize = a->size;
					if (bestSize == size)
						return best;
				}
				a = a->next;
			}
		}
		return best;
	}

	// Carve an allocation from a free Alloc node (caller holds mutex)
	Alloc *_carveFromFreeAlloc(Alloc *curAlloc, size_t size)
	{
		Slab *slab = curAlloc->ownerSlab;
		slab->lastUsedEpoch = ++allocEpoch;

		if (curAlloc->size == size || slab->poolClass == POOL_HUGE)
		{
			curAlloc->free = false;
			curAlloc->h8cls = 0;
			curAlloc->h8tid = NULL;
			curAlloc->h8stale = false;
			slab->activeAllocs++;
			slab->freeBytes -= curAlloc->size;
			return curAlloc;
		}

		Alloc *newAlloc = new Alloc();
		newAlloc->ownerSlab = slab;
		newAlloc->ptr = curAlloc->ptr;
		newAlloc->size = size;
		newAlloc->free = false;

		curAlloc->ptr = &(curAlloc->ptr[size]);
		curAlloc->size -= size;

		if (curAlloc->prev == NULL)
			slab->first = newAlloc;
		else
			curAlloc->prev->next = newAlloc;
		newAlloc->prev = curAlloc->prev;
		newAlloc->next = curAlloc;
		curAlloc->prev = newAlloc;

		slab->activeAllocs++;
		slab->freeBytes -= size;
		return newAlloc;
	}

	// Safe same-stream immediate reuse for single-stream scratch buffers (never splits or exposes remainder)
	Alloc *_tryReuseSameStreamPending(size_t size, cudaStream_t reqStream, std::thread::id reqThread)
	{
		size_t bestIdx = (size_t)-1;
		size_t bestSize = (size_t)-1;
		const size_t maxReuse = (size <= SIZE_MAX / 2) ? (size * 2) : SIZE_MAX;
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			Alloc *a = pendingFrees[i];
			if (!a->free && a->freeWhenReady &&
			    a->size >= size && a->size <= maxReuse &&
			    _sameStreamAndThread(a->ownerStream, a->ownerThread, reqStream, reqThread))
			{
				if (a->size < bestSize)
				{
					bestSize = a->size;
					bestIdx = i;
					if (a->size == size)
						break;
				}
			}
		}
		if (bestIdx == (size_t)-1)
			return NULL;

		Alloc *a = pendingFrees[bestIdx];
		pendingFrees[bestIdx] = pendingFrees.back();
		pendingFrees.pop_back();
		a->inPendingList = false;
		a->freeWhenReady = false;
		a->h8cls = 0;
		a->h8tid = NULL;
		a->h8stale = false;
		if (a->readyEvent != 0)
		{
			_releaseEvent(a->readyEvent);
			a->readyEvent = 0;
		}
		a->free = false;
		if (a->ownerSlab != NULL)
			a->ownerSlab->lastUsedEpoch = ++allocEpoch;
		return a;
	}

	//Free allocs with recorded ready events (caller holds mutex)
	bool _syncReadyEvents()
	{
		bool somethingReady(false);
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			Alloc *a = pendingFrees[i];
			if (!a->free && a->freeWhenReady && a->readyEvent != 0)
			{
				DEBUG_HANDLE_ERROR(cudaEventSynchronize(a->readyEvent));
				somethingReady = true;
			}
		}
		// Fallback check for any stray nodes marked via deprecated Alloc::doFreeWhenReady()
		if (!somethingReady)
		{
			if (cache)
			{
				for (size_t s = 0; s < slabs.size(); s++)
				{
					Alloc *a = slabs[s]->first;
					while (a != NULL)
					{
						if (!a->free && a->freeWhenReady && a->readyEvent != 0)
						{
							DEBUG_HANDLE_ERROR(cudaEventSynchronize(a->readyEvent));
							somethingReady = true;
						}
						a = a->next;
					}
				}
			}
			else
			{
				Alloc *a = first;
				while (a != NULL)
				{
					if (!a->free && a->freeWhenReady && a->readyEvent != 0)
					{
						DEBUG_HANDLE_ERROR(cudaEventSynchronize(a->readyEvent));
						somethingReady = true;
					}
					a = a->next;
				}
			}
		}
		return somethingReady;
	}

	// O(P) scan of pendingFrees instead of O(N^2) linked-list restart (caller holds mutex)
	bool _freeReadyAllocs()
	{
		bool somethingFreed(false);
		size_t write_idx = 0;
		for (size_t i = 0; i < pendingFrees.size(); i++)
		{
			Alloc *curr = pendingFrees[i];
			if (curr->free || !curr->freeWhenReady)
			{
				curr->inPendingList = false;
				continue;
			}
			if (curr->readyEvent != 0)
			{
				cudaError_t e = cudaEventQuery(curr->readyEvent);
				if (e == cudaSuccess)
				{
					curr->inPendingList = false;
					_free(curr);
					somethingFreed = true;
				}
				else if (e == cudaErrorNotReady)
				{
					pendingFrees[write_idx++] = curr;
				}
				else
				{
					// Exception-safe compaction before throwing so already-freed entries cannot remain in pendingFrees
					for (size_t rem = i; rem < pendingFrees.size(); rem++)
						pendingFrees[write_idx++] = pendingFrees[rem];
					pendingFrees.resize(write_idx);
					_printState();
					HandleError(e, __FILE__, __LINE__);
				}
			}
			else
			{
				pendingFrees[write_idx++] = curr;
			}
		}
		pendingFrees.resize(write_idx);
		return somethingFreed;
	}

	size_t _getIdleSlabBytes() const
	{
		size_t idle = 0;
		for (size_t s = 0; s < slabs.size(); s++)
		{
			if (slabs[s]->activeAllocs == 0)
				idle += slabs[s]->totalBytes;
		}
		return idle;
	}

	// Detach completely-free (activeAllocs == 0) slabs into `outSlabs` for cudaFree outside mutex.
	// If `shedAll` is true, detaches all idle slabs; otherwise sheds LRU idle slabs until
	// remaining idle bytes <= targetIdleBytes (and totalSize <= targetTotalBytes when specified).
	// Caller MUST hold both growMutex and mutex.
	void _detachIdleSlabs(std::vector<Slab*> &outSlabs, bool shedAll, size_t targetIdleBytes = 0, size_t targetTotalBytes = SIZE_MAX)
	{
		if (!dynamicMode || slabs.empty())
			return;

		std::vector<size_t> idleIdx;
		size_t curIdle = 0;
		for (size_t s = 0; s < slabs.size(); s++)
		{
			if (slabs[s]->activeAllocs == 0 && slabs[s]->poolClass != POOL_STATIC)
			{
				idleIdx.push_back(s);
				curIdle += slabs[s]->totalBytes;
			}
		}
		if (idleIdx.empty())
			return;

		if (!shedAll)
		{
			if (curIdle <= targetIdleBytes && totalSize <= targetTotalBytes)
				return;
			std::sort(idleIdx.begin(), idleIdx.end(), [&](size_t a, size_t b) {
				return slabs[a]->lastUsedEpoch < slabs[b]->lastUsedEpoch;
			});
		}

		std::vector<bool> removeMask(slabs.size(), false);
		outSlabs.reserve(outSlabs.size() + idleIdx.size());
		for (size_t k = 0; k < idleIdx.size(); k++)
		{
			if (!shedAll && curIdle <= targetIdleBytes && totalSize <= targetTotalBytes)
				break;
			const size_t idx = idleIdx[k];
			Slab *slab = slabs[idx];
			removeMask[idx] = true;
			curIdle -= slab->totalBytes;
			if (totalSize >= slab->totalBytes)
				totalSize -= slab->totalBytes;
			else
				totalSize = 0;
			if (slab->poolClass == POOL_SMALL && smallSlabCount > 0)
				smallSlabCount--;
			else if (slab->poolClass == POOL_MED && medSlabCount > 0)
				medSlabCount--;
			outSlabs.push_back(slab);
		}

		size_t w = 0;
		for (size_t s = 0; s < slabs.size(); s++)
		{
			if (!removeMask[s])
				slabs[w++] = slabs[s];
		}
		slabs.resize(w);
	}

	// Free detached slabs outside mutex (caller holds growMutex, device guard active).
	static void _destroyDetachedSlabs(std::vector<Slab*> &detached)
	{
		for (size_t s = 0; s < detached.size(); s++)
		{
			Slab *slab = detached[s];
			if (slab == NULL)
				continue;
			if (slab->base != NULL)
			{
				cudaError_t fe = cudaFree(slab->base);
				if (fe != cudaSuccess)
					cudaGetLastError();
				slab->base = NULL;
			}
			Alloc *a = slab->first;
			while (a != NULL)
			{
				Alloc *nL = a->next;
				delete a;
				a = nL;
			}
			slab->first = NULL;
			delete slab;
		}
		detached.clear();
	}

	size_t _getTotalFreeSpace()
	{
		if (cache)
		{
			size_t total = 0;
			for (size_t s = 0; s < slabs.size(); s++)
				total += slabs[s]->freeBytes;
			return total;
		}
		else
		{
			size_t freeMem = 0, totalMem = 0;
			DEBUG_HANDLE_ERROR(cudaMemGetInfo(&freeMem, &totalMem));
			return freeMem;
		}
	}

	size_t _getTotalUsedSpace()
	{
		size_t total = 0;
		if (cache)
		{
			for (size_t s = 0; s < slabs.size(); s++)
			{
				if (slabs[s]->totalBytes >= slabs[s]->freeBytes)
					total += (slabs[s]->totalBytes - slabs[s]->freeBytes);
			}
		}
		else
		{
			Alloc *a = first;
			while (a != NULL)
			{
				if (!a->free)
					total += a->size;
				a = a->next;
			}
		}
		return total;
	}

	size_t _getNumberOfAllocs()
	{
		size_t total = 0;
		if (cache)
		{
			for (size_t s = 0; s < slabs.size(); s++)
				total += slabs[s]->activeAllocs;
		}
		else
		{
			Alloc *a = first;
			while (a != NULL)
			{
				if (!a->free)
					total++;
				a = a->next;
			}
		}
		return total;
	}

	size_t _getLargestContinuousFreeSpace()
	{
		if (cache)
		{
			size_t largest = 0;
			for (size_t s = 0; s < slabs.size(); s++)
			{
				Alloc *a = slabs[s]->first;
				while (a != NULL)
				{
					if (a->free && a->size > largest)
						largest = a->size;
					a = a->next;
				}
			}
			return largest;
		}
		else
			return _getTotalFreeSpace();
	}

	void _printState()
	{
		if (cache)
		{
			size_t grandTotal = 0;
			for (size_t s = 0; s < slabs.size(); s++)
			{
				Slab *slab = slabs[s];
				printf("Slab[%zu cls=%d active=%zu]: ", s, (int)slab->poolClass, slab->activeAllocs);
				size_t stot = 0;
				Alloc *a = slab->first;
				while (a != NULL)
				{
					stot += a->size;
					if (a->free)
						printf("[%luB] ", (unsigned long) a->size);
					else if (a->freeWhenReady)
						printf("<%luB> ", (unsigned long) a->size);
					else
						printf("(%luB) ", (unsigned long) a->size);
					a = a->next;
				}
				printf("= %luB\n", (unsigned long) stot);
				grandTotal += stot;
			}
			printf("Total pool = %luB (slabs=%zu, idle=%luB)\n",
			       (unsigned long)grandTotal, slabs.size(), (unsigned long)_getIdleSlabBytes());
		}
		else
		{
			size_t total = 0;
			Alloc *a = first;
			while (a != NULL)
			{
				total += a->size;
				if (a->free)
					printf("[%luB] ", (unsigned long) a->size);
				else if (a->freeWhenReady)
					printf("<%luB> ", (unsigned long) a->size);
				else
					printf("(%luB) ", (unsigned long) a->size);
				a = a->next;
			}
			printf("= %luB\n", (unsigned long) total);
		}
		fflush(stdout);
	}

	void _free(Alloc* a)
	{
		if (a == NULL || a->free)
			return;

#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		size_t guardCount = a->guardCount;
		if (guardCount > 0 && a->guardPtr != NULL)
		{
			std::vector<BYTE> guards(guardCount);
			cudaStream_t stream = 0;
			CudaShortcuts::cpyDeviceToHost<BYTE>( a->guardPtr, guards.data(), guardCount, stream);
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
			for (size_t i = 0; i < guardCount; i ++)
				if (guards[i] != GUARD_VALUE)
				{
					fprintf (stderr, "ERROR: CORRUPTED BYTE GUARDS DETECTED\n");

					char ** messages = backtrace_symbols(a->backtrace, a->backtraceSize);

					// skip first stack frame (points here)
					for (size_t bi = 1; bi < a->backtraceSize && messages != NULL; ++bi)
					{
						char *mangled_name = 0, *offset_begin = 0, *offset_end = 0;

						for (char *p = messages[bi]; *p; ++p)
						{
							if (*p == '(')
								mangled_name = p;
							else if (*p == '+')
								offset_begin = p;
							else if (*p == ')')
							{
								offset_end = p;
								break;
							}
						}

						if (mangled_name && offset_begin && offset_end && mangled_name < offset_begin)
						{
							*mangled_name++ = '\0';
							*offset_begin++ = '\0';
							*offset_end++ = '\0';

							int status;
							char * real_name = abi::__cxa_demangle(mangled_name, 0, 0, &status);
							if (status == 0)
							{
								std::cerr << "[bt]: (" << bi << ") " << messages[bi] << " : "
										  << real_name << "+" << offset_begin << offset_end
										  << std::endl;
							}
							else
							{
								std::cerr << "[bt]: (" << bi << ") " << messages[bi] << " : "
										  << mangled_name << "+" << offset_begin << offset_end
										  << std::endl;
							}
						}
						else
						{
							std::cerr << "[bt]: (" << bi << ") " << messages[bi] << std::endl;
						}
					}
					std::cerr << std::endl;

					exit(EXIT_FAILURE);
				}
		}
#endif

		if (a->inPendingList)
			_removeFromPending(a);

		a->free = true;

		// Return event to pool and clear deferred-free state
		if (a->readyEvent != 0)
		{
			_releaseEvent(a->readyEvent);
			a->readyEvent = 0;
		}
		a->freeWhenReady = false;
		a->h8cls = 0;
		a->h8tid = NULL;
		a->h8stale = false;

		if (cache)
		{
			Slab *slab = a->ownerSlab;
			// CRITICAL: update slab accounting BEFORE coalescing mutates a->size
			if (slab != NULL)
			{
				if (slab->activeAllocs > 0)
					slab->activeAllocs--;
				slab->freeBytes += a->size;
				slab->lastUsedEpoch = ++allocEpoch;
			}

			// Previous neighbor is free, concatenate strictly within this slab
			if (a->prev != NULL && a->prev->free)
			{
				a->size += a->prev->size;
				a->ptr = a->prev->ptr;

				Alloc *ppL = a->prev->prev;
				if (ppL == NULL)
				{
					if (slab != NULL)
						slab->first = a;
				}
				else
					ppL->next = a;

				delete a->prev;
				a->prev = ppL;
			}

			// Next neighbor is free, concatenate strictly within this slab
			if (a->next != NULL && a->next->free)
			{
				a->size += a->next->size;

				Alloc *nnL = a->next->next;
				if (nnL != NULL)
					nnL->prev = a;
				delete a->next;
				a->next = nnL;
			}
		}
		else
		{
			if (a->ptr != NULL)
				DEBUG_HANDLE_ERROR(cudaFree(a->ptr));
			a->ptr = NULL;

			if (a->prev != NULL)
				a->prev->next = a->next;
			else
				first = a->next;

			if (a->next != NULL)
				a->next->prev = a->prev;

			delete a;
		}
	};

	void _setupStatic()
	{
		if (totalSize > 0)
		{
			BYTE *rawPtr = NULL;
			HANDLE_ERROR(cudaMalloc((void**)&rawPtr, totalSize));

			Slab *slab = NULL;
			Alloc *root = NULL;
			try
			{
				slab = new Slab();
				root = new Alloc();
				slabs.reserve(slabs.size() + 1);
			}
			catch (...)
			{
				delete root;
				delete slab;
				cudaFree(rawPtr);
				throw;
			}

			slab->base = rawPtr;
			slab->totalBytes = totalSize;
			slab->poolClass = POOL_STATIC;
			slab->activeAllocs = 0;
			slab->freeBytes = totalSize;
			slab->lastUsedEpoch = ++allocEpoch;

			root->ownerSlab = slab;
			root->ptr = rawPtr;
			root->size = totalSize;
			root->free = true;
			slab->first = root;

			slabs.push_back(slab);
			cache = true;
			dynamicMode.store(false, std::memory_order_release);
			first = NULL;
		}
		else
		{
			cache = false;
			dynamicMode.store(false, std::memory_order_release);
			first = new Alloc();
			first->prev = NULL;
			first->next = NULL;
			first->size = 0;
			first->free = true;
		}
	}

	// Caller holds growMutex and mutex (and ScopedCudaDevice active)
	void _clear()
	{
		pendingFrees.clear();

		// Free all slabs (MODE_STATIC_SLAB & MODE_DYNAMIC_POOL)
		for (size_t s = 0; s < slabs.size(); s++)
		{
			Slab *slab = slabs[s];
			if (slab == NULL)
				continue;
			if (slab->base != NULL)
			{
				cudaError_t fe = cudaFree(slab->base);
				if (fe != cudaSuccess)
					cudaGetLastError();
				slab->base = NULL;
			}
			Alloc *a = slab->first;
			while (a != NULL)
			{
				Alloc *nL = a->next;
				delete a;
				a = nL;
			}
			slab->first = NULL;
			delete slab;
		}
		slabs.clear();
		smallSlabCount = 0;
		medSlabCount = 0;

		// Free all uncached allocations (MODE_UNCACHED: fix latent multi-node leak)
		Alloc *a = first;
		while (a != NULL)
		{
			Alloc *nL = a->next;
			if (a->ptr != NULL)
			{
				cudaError_t fe = cudaFree(a->ptr);
				if (fe != cudaSuccess)
					cudaGetLastError();
				a->ptr = NULL;
			}
			delete a;
			a = nL;
		}
		first = NULL;
		totalSize = 0;
	}

	// Host pinned pool helpers (caller holds hostMutex)
	static inline size_t _hostBucketIndex(size_t bytes, size_t &bucketBytes)
	{
		size_t b = 0;
		size_t sz = (size_t)1 << HOST_POOL_MIN_SHIFT;
		while (sz < bytes && b + 1 < HOST_POOL_NUM_BUCKETS)
		{
			sz <<= 1;
			b++;
		}
		bucketBytes = sz;
		return b;
	}

	cudaEvent_t _acquireHostEvent()
	{
		if (!hostEventPool.empty())
		{
			cudaEvent_t ev = hostEventPool.back();
			hostEventPool.pop_back();
			return ev;
		}
		cudaEvent_t ev = 0;
		DEBUG_HANDLE_ERROR(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
		return ev;
	}

	void _releaseHostEvent(cudaEvent_t ev)
	{
		if (ev == 0)
			return;
		if (hostEventPool.size() < MAX_POOLED_EVENTS)
			hostEventPool.push_back(ev);
		else
			DEBUG_HANDLE_ERROR(cudaEventDestroy(ev));
	}

	void _reclaimReadyHostAllocs()
	{
		size_t write_idx = 0;
		for (size_t i = 0; i < hostPendingFrees.size(); i++)
		{
			HostPendingFree &hpf = hostPendingFrees[i];
			cudaError_t e = cudaEventQuery(hpf.ev);
			if (e == cudaSuccess)
			{
				_releaseHostEvent(hpf.ev);
				hostFreeBuckets[hpf.bucketIdx].push_back(hpf.ptr);
			}
			else if (e == cudaErrorNotReady)
			{
				hostPendingFrees[write_idx++] = hpf;
			}
			else
			{
				// Exception-safe compaction before throwing so already-freed entries cannot be double-freed
				for (size_t rem = i; rem < hostPendingFrees.size(); rem++)
					hostPendingFrees[write_idx++] = hostPendingFrees[rem];
				hostPendingFrees.resize(write_idx);
				HandleError(e, __FILE__, __LINE__);
			}
		}
		hostPendingFrees.resize(write_idx);
	}

	void _clearHostPool()
	{
		for (size_t i = 0; i < hostPendingFrees.size(); i++)
		{
			if (hostPendingFrees[i].ev != 0)
			{
				cudaEventSynchronize(hostPendingFrees[i].ev);
				cudaEventDestroy(hostPendingFrees[i].ev);
			}
			if (hostPendingFrees[i].ptr != NULL)
				cudaFreeHost(hostPendingFrees[i].ptr);
		}
		hostPendingFrees.clear();
		for (size_t b = 0; b < HOST_POOL_NUM_BUCKETS; b++)
		{
			for (size_t i = 0; i < hostFreeBuckets[b].size(); i++)
				cudaFreeHost(hostFreeBuckets[b][i]);
			hostFreeBuckets[b].clear();
		}
		for (size_t i = 0; i < hostEventPool.size(); i++)
			cudaEventDestroy(hostEventPool[i]);
		hostEventPool.clear();
		hostPoolBytes = 0;
	}

public:

	CudaCustomAllocator(size_t size, size_t alignmentSize_, int devId = -1):
		first(NULL),
		totalSize(size),
		alignmentSize(alignmentSize_ > 0 ? alignmentSize_ : 256),
		cache(true),
		dynamicMode(false),
		deviceId(devId),
		softBudgetBytes(0),
		reserveBytes(0),
		hardFloorBytes(DESPERATION_RESERVE),
		deviceShares(1),
		hardReserve(false),
		initFreeBytes(0),
		threadHint(1),
		h8TcEffectiveCap(_h8TcMaxBytes()),
		smallSlabCount(0),
		medSlabCount(0),
		allocEpoch(0),
		localSeenPressureEpoch(0),
		syncingWaiters(0),
		hostPoolBytes(0),
		h8Lazy(!(std::getenv("RELION_H8_LAZY") != NULL && std::getenv("RELION_H8_LAZY")[0] == '0')),
		h8PollEvery((std::getenv("RELION_H8_POLL_EVERY") && *std::getenv("RELION_H8_POLL_EVERY"))
			? (unsigned)std::max(1, std::atoi(std::getenv("RELION_H8_POLL_EVERY"))) : 16u),
		h8Calls(0),
		h8gen(_nextH8Gen()),
		h8flushEpoch(0)
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		_setupStatic();

		omp_init_lock(&growMutex);
		omp_init_lock(&mutex);
		omp_init_lock(&hostMutex);
	}

	void setDeviceId(int devId)
	{
		Lock gl(&growMutex);
		Lock ml(&mutex);
		deviceId.store(devId, std::memory_order_relaxed);
	}

	inline size_t i103PeakPoolBytes() const
	{
		return i103PeakSize;
	}

	inline bool isDynamicMode() const
	{
		return dynamicMode.load(std::memory_order_relaxed);
	}

	inline size_t getInitFreeBytes() const
	{
		return initFreeBytes.load(std::memory_order_relaxed);
	}

	inline int getThreadHint() const
	{
		return threadHint.load(std::memory_order_relaxed);
	}

	inline size_t getReserveBytes() const
	{
		return reserveBytes;
	}

	// 3-tier runtime free-VRAM admission policy (shared-GPU scaled when deviceShares > 1):
	//   Tier 0 (Abundant):       avail >= tier1AvailFloor (4 GiB solo / 3 GiB shared) && freePerThr >= 512 MiB (or non-dynamic/unknown)
	//   Tier 1 (Moderate-tight): tier2AvailFloor <= avail < tier1AvailFloor || 200 MiB <= freePerThr < 512 MiB
	//   Tier 2 (Very tight):     avail < tier2AvailFloor (2 GiB solo / 1.5 GiB shared) || freePerThr < 200 MiB
	inline int getVramAdmissionTier() const
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return 0;
		const size_t avail = initFreeBytes.load(std::memory_order_relaxed);
		if (avail == 0)
			return 0;
		const int shares = std::max(1, deviceShares);
		const size_t perRankReserve = reserveBytes / (size_t)shares;
		const int n_thr = std::max(1, threadHint.load(std::memory_order_relaxed));
		const size_t freePerThr = (avail > perRankReserve) ? ((avail - perRankReserve) / (size_t)n_thr) : 0;
		const size_t tier2AvailFloor = (shares > 1) ? ((size_t)1536 << 20) : ((size_t)2048 << 20);
		const size_t tier1AvailFloor = (shares > 1) ? ((size_t)3072 << 20) : ((size_t)4096 << 20);
		if (avail < tier2AvailFloor || freePerThr < (200ULL << 20))
			return 2;
		if (avail < tier1AvailFloor || freePerThr < (512ULL << 20))
			return 1;
		return 0;
	}

	void refreshFreeMemoryHint()
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) == cudaSuccess)
		{
			size_t curPoolFree = 0;
			int shares = 1;
			{
				Lock ml(&mutex);
				curPoolFree = _getTotalFreeSpace();
				shares = (deviceShares > 0) ? deviceShares : 1;
			}
			const size_t perRankFree = (memFree / (size_t)shares) + curPoolFree;
			initFreeBytes.store(perRankFree, std::memory_order_relaxed);
			const size_t newCap = _computeH8TcCap(perRankFree, shares);
			const size_t oldCap = h8TcEffectiveCap.exchange(newCap, std::memory_order_relaxed);
			if (newCap < oldCap)
			{
				_h8FlushMine(_h8Mine());
				h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
			}
		}
		else
		{
			cudaGetLastError();
		}
	}

	void resize(size_t size)
	{
		_h8FlushMine(_h8Mine());
		Lock gl(&growMutex);
		Lock ml(&mutex);
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		dynamicMode.store(false, std::memory_order_release);
		h8gen.store(_nextH8Gen(), std::memory_order_release);
		_clear();
		pressureShm.detach();
		initFreeBytes.store(0, std::memory_order_relaxed);
		h8TcEffectiveCap.store(_h8TcMaxBytes(), std::memory_order_relaxed);
		totalSize = size;
		_setupStatic();
	}

#ifndef CUDA_NO_CUSTOM_ALLOCATION
	void enableDynamicMode(int devId, size_t softBudget, size_t reserve, int shares = 1, bool hardRes = false, size_t hardFloor = 0, int nrThreads = 1)
	{
		_h8FlushMine(_h8Mine());
		Lock gl(&growMutex);
		Lock ml(&mutex);
		dynamicMode.store(false, std::memory_order_release);
		h8gen.store(_nextH8Gen(), std::memory_order_release);
		deviceId.store(devId, std::memory_order_relaxed);
		ScopedCudaDevice devGuard(devId);
		_clear();
		cache = true;
		softBudgetBytes = softBudget;
		reserveBytes = reserve;
		deviceShares = (shares > 0) ? shares : 1;
		threadHint.store((nrThreads > 0) ? nrThreads : 1, std::memory_order_relaxed);
		hardReserve = hardRes;
		hardFloorBytes = hardRes ? std::max<size_t>(hardFloor, DESPERATION_RESERVE) : DESPERATION_RESERVE;
		smallSlabCount = 0;
		medSlabCount = 0;
		totalSize = 0;
		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) == cudaSuccess)
		{
			const size_t perRankFree = memFree / (size_t)deviceShares;
			initFreeBytes.store(perRankFree, std::memory_order_relaxed);
			h8TcEffectiveCap.store(_computeH8TcCap(perRankFree, deviceShares), std::memory_order_relaxed);
		}
		else
		{
			cudaGetLastError();
			initFreeBytes.store(0, std::memory_order_relaxed);
			h8TcEffectiveCap.store(_h8TcMaxBytes(), std::memory_order_relaxed);
		}
		pressureShm.attach(devId);
		localSeenPressureEpoch.store(pressureShm.current(), std::memory_order_relaxed);
		// Publish dynamicMode LAST with release semantics after all state and SHM are initialized
		dynamicMode.store(true, std::memory_order_release);
	}
#endif

	struct ScopedUnlockableLock
	{
		omp_lock_t *lk;
		bool owned;
		explicit ScopedUnlockableLock(omp_lock_t *l, bool deferLock = false) : lk(l), owned(!deferLock)
		{
			if (!deferLock)
				omp_set_lock(lk);
		}
		void unlock() { if (owned) { omp_unset_lock(lk); owned = false; } }
		void lock() { if (!owned) { omp_set_lock(lk); owned = true; } }
		~ScopedUnlockableLock() { if (owned) omp_unset_lock(lk); }
	};

	struct SyncWaiterGuard
	{
		CudaCustomAllocator *self;
		ScopedUnlockableLock &lk;
		bool active;
		SyncWaiterGuard(CudaCustomAllocator *s, ScopedUnlockableLock &l) : self(s), lk(l), active(true)
		{
			self->syncingWaiters++;
		}
		void finish()
		{
			if (!active) return;
			active = false;
			lk.lock();
			self->syncingWaiters--;
			if (self->syncingWaiters == 0)
				self->_drainDeferredEvents();
		}
		~SyncWaiterGuard()
		{
			if (active)
			{
				active = false;
				lk.lock();
				self->syncingWaiters--;
				if (self->syncingWaiters == 0)
					self->_drainDeferredEvents();
			}
		}
	};

	void trimIdleSlabs(uint64_t observedEpoch = 0)
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return;
		_h8FlushMine(_h8Mine());
		h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		std::vector<Slab*> detached;
		ScopedUnlockableLock gl(&growMutex);
		{
			ScopedUnlockableLock ml(&mutex);
			if (!dynamicMode.load(std::memory_order_relaxed))
				return;
			uint64_t latest = pressureShm.current();
			uint64_t nextEpoch = (observedEpoch > latest) ? observedEpoch : latest;
			localSeenPressureEpoch.store(nextEpoch, std::memory_order_relaxed);
			_freeReadyAllocs();
			_detachIdleSlabs(detached, /*shedAll=*/true);
		}
		_destroyDetachedSlabs(detached);
	}

	inline void flushThreadCache()
	{
		_h8FlushMine(_h8Mine());
	}

	size_t getTotalSize()
	{
		Lock ml(&mutex);
		return totalSize;
	}

	// Non-fatal speculative allocation for optional caches (A2 projection matrix / workspace).
	Alloc* tryAlloc(size_t requestedSize, size_t keepFree = 0)
	{
		if (requestedSize == 0 || !cache)
			return NULL;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t curPress = pressureShm.current();
			if (curPress != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(curPress);
		}
		size_t size = requestedSize;
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		size += alignmentSize * GUARD_SIZE;
#endif
		size = _alignUp(size, alignmentSize);

		ScopedUnlockableLock gl(&growMutex, /*deferLock=*/true);
		ScopedUnlockableLock ml(&mutex);
		_freeReadyAllocs();

		auto _initMemGuard = [&](Alloc *out) -> Alloc*
		{
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
			if (out != NULL && size >= alignmentSize * GUARD_SIZE)
			{
				out->guardPtr = out->ptr + size - alignmentSize * GUARD_SIZE;
				out->guardCount = alignmentSize * GUARD_SIZE;
				CudaShortcuts::memInit<BYTE>(out->guardPtr, GUARD_VALUE, out->guardCount, 0);
				DEBUG_HANDLE_ERROR(cudaStreamSynchronize(0));
			}
#endif
			return out;
		};

		if (!dynamicMode.load(std::memory_order_relaxed))
		{
			if (_getTotalFreeSpace() < size + keepFree)
				return NULL;
			Alloc *curAlloc = _findBestFitFree(size);
			if (curAlloc == NULL)
				return NULL;
			return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
		}

		// Bug B fix: carving an already-allocated free block uses 0 bytes of new driver VRAM,
		// but must still respect keepFree/reserveBytes (and whole-slab consumption for POOL_HUGE).
		// Fast-path when pool free space alone covers consumed + minFree, OR on solo-GPU Tier 0
		// when availHint comfortably exceeds totalSize + consumed + minFree + 1 GiB margin;
		// otherwise fall through to growMutex + cudaMemGetInfo() so real driver memFree is checked.
		Alloc *curAlloc = _findBestFitFree(size);
		if (curAlloc != NULL)
		{
			const PoolClass foundCls = (curAlloc->ownerSlab != NULL) ? curAlloc->ownerSlab->poolClass : _poolClassForSize(size);
			const size_t consumed = (foundCls == POOL_HUGE) ? curAlloc->size : size;
			const size_t minFree = std::max(keepFree, reserveBytes);
			constexpr size_t kTier0Margin = 1024ULL << 20;
			const size_t freeSpace = _getTotalFreeSpace();
			const bool poolCovers = (freeSpace >= consumed) && ((freeSpace - consumed) >= minFree);
			const size_t availHint = initFreeBytes.load(std::memory_order_relaxed);
			const bool tier0SafeFastPath = (deviceShares <= 1) && (getVramAdmissionTier() == 0) &&
					(availHint > kTier0Margin) &&
					((availHint - kTier0Margin) > totalSize) &&
					((availHint - kTier0Margin - totalSize) > consumed) &&
					((availHint - kTier0Margin - totalSize - consumed) > minFree);
			if (poolCovers || tier0SafeFastPath)
				return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
		}

		ml.unlock();
		gl.lock();
		ml.lock();
		_freeReadyAllocs();
		curAlloc = _findBestFitFree(size);
		const size_t curTotalPool = totalSize;
		const size_t curSmallSlabs = smallSlabCount;
		const size_t curMedSlabs = medSlabCount;
		ml.unlock();

		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess)
		{
			cudaGetLastError();
			return NULL;
		}
		const size_t minFree = std::max(keepFree, reserveBytes);

		if (curAlloc != NULL)
		{
			ml.lock();
			curAlloc = _findBestFitFree(size);
			if (curAlloc != NULL)
			{
				const PoolClass foundCls = (curAlloc->ownerSlab != NULL) ? curAlloc->ownerSlab->poolClass : _poolClassForSize(size);
				const size_t consumed = (foundCls == POOL_HUGE) ? curAlloc->size : size;
				if (memFree >= minFree || (memFree + _getTotalFreeSpace() >= consumed + minFree))
					return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
				ml.unlock();
				return NULL;
			}
			ml.unlock();
			// Free block was stolen while mutex was unlocked for cudaMemGetInfo(); fall through to slab growth.
		}

		const PoolClass pcls = _poolClassForSize(size);
		size_t allocBytes = size;
		if (pcls == POOL_SMALL)
		{
			size_t geom = (curSmallSlabs >= 2) ? SMALL_SLAB_MAX : ((curSmallSlabs == 1) ? SMALL_SLAB_INIT * 2 : SMALL_SLAB_INIT);
			allocBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
		}
		else if (pcls == POOL_MED)
		{
			size_t geom = (curMedSlabs >= 1) ? MED_SLAB_MAX : MED_SLAB_INIT;
			allocBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
		}
		else
		{
			size_t bucketed = _roundUpHugeBucket(size);
			allocBytes = (memFree >= minFree && (memFree - minFree) >= bucketed) ? bucketed : _alignUp(size, alignmentSize);
		}
		allocBytes = _alignUp(allocBytes, alignmentSize);

		if (deviceShares > 1 && softBudgetBytes > 0)
		{
			if (curTotalPool + size > softBudgetBytes)
				return NULL;
			const size_t budgetRem = softBudgetBytes - curTotalPool;
			if (allocBytes > budgetRem)
			{
				allocBytes = (pcls == POOL_HUGE)
						? size
						: std::max(size, (budgetRem / alignmentSize) * alignmentSize);
			}
		}

		// Bug A fix: never shed idle slabs unconditionally on speculative tryAlloc().
		// 1) Shrink-before-shed if current driver memFree already covers (size + minFree).
		// 2) Feasibility pre-check: if memFree + idleSlabs < size + minFree, return NULL with 0 cudaFree().
		// 3) Deficit-only LRU shed: detach only enough LRU idle slabs to cover the deficit.
		const size_t availForGrow = (memFree > minFree) ? (memFree - minFree) : 0;
		if (availForGrow < allocBytes)
		{
			if (availForGrow >= size)
			{
				if (pcls == POOL_HUGE)
				{
					allocBytes = size;
				}
				else
				{
					const size_t shrunk = (availForGrow / SLAB_MIN_GRAN) * SLAB_MIN_GRAN;
					size_t clamped = std::max(size, std::min(allocBytes, shrunk));
					if (clamped > availForGrow)
						clamped = std::max(size, (availForGrow / alignmentSize) * alignmentSize);
					allocBytes = clamped;
				}
			}
			else
			{
				std::vector<Slab*> detached;
				ml.lock();
				_freeReadyAllocs();
				curAlloc = _findBestFitFree(size);
				if (curAlloc != NULL)
				{
					const PoolClass foundCls = (curAlloc->ownerSlab != NULL) ? curAlloc->ownerSlab->poolClass : pcls;
					const size_t consumed = (foundCls == POOL_HUGE) ? curAlloc->size : size;
					if (memFree >= minFree || (memFree + _getTotalFreeSpace() >= consumed + minFree))
						return _initMemGuard(_carveFromFreeAlloc(curAlloc, size));
					ml.unlock();
					return NULL;
				}
				const size_t curIdlePool = _getIdleSlabBytes();
				const size_t deficit = (memFree < minFree)
						? (size + (minFree - memFree))
						: (size - (memFree - minFree));
				if (curIdlePool < deficit)
				{
					ml.unlock();
					return NULL;
				}
				const size_t targetIdle = (curIdlePool > deficit) ? (curIdlePool - deficit) : 0;
				_detachIdleSlabs(detached, /*shedAll=*/false, targetIdle);
				ml.unlock();

				if (!detached.empty())
				{
					_destroyDetachedSlabs(detached);
					if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess)
					{
						cudaGetLastError();
						return NULL;
					}
				}
				const size_t postAvail = (memFree > minFree) ? (memFree - minFree) : 0;
				if (postAvail < size)
					return NULL;
				allocBytes = size;
			}
		}

		BYTE *rawPtr = NULL;
		cudaError_t merr = cudaMalloc((void**)&rawPtr, allocBytes);
		if (merr != cudaSuccess || rawPtr == NULL)
		{
			cudaGetLastError();
			return NULL;
		}
		Slab *slab = new Slab();
		slab->poolClass = pcls;
		slab->base = rawPtr;
		slab->totalBytes = allocBytes;
		slab->freeBytes = allocBytes;
		Alloc *root = new Alloc();
		root->ownerSlab = slab;
		root->ptr = rawPtr;
		root->size = allocBytes;
		root->free = true;
		slab->first = root;

		ml.lock();
		slab->lastUsedEpoch = ++allocEpoch;
		slabs.push_back(slab);
		totalSize += allocBytes;
		if (totalSize > i103PeakSize) i103PeakSize = totalSize;
		if (pcls == POOL_SMALL) smallSlabCount++;
		else if (pcls == POOL_MED) medSlabCount++;
		Alloc *out = _initMemGuard(_carveFromFreeAlloc(root, size));
		return out;
	}

	bool canServe(size_t bytes, size_t nAllocs, size_t keepFree = 0)
	{
		size_t need = bytes + nAllocs * alignmentSize;
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		need += nAllocs * alignmentSize * GUARD_SIZE;
#endif
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		if (!cache)
		{
			size_t memFree = 0, memTotal = 0;
			if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess) { cudaGetLastError(); return false; }
			return memFree >= need + keepFree;
		}
		size_t poolFree = 0, largestFree = 0, curTotalPool = 0;
		bool dyn = false;
		{
			Lock ml(&mutex);
			_freeReadyAllocs();
			poolFree = _getTotalFreeSpace();
			largestFree = _getLargestContinuousFreeSpace();
			curTotalPool = totalSize;
			dyn = dynamicMode.load(std::memory_order_relaxed);
		}
		if (!dyn)
			return (poolFree >= need + keepFree) && (largestFree >= need);
		if (poolFree >= need + keepFree && largestFree >= need)
			return true;
		size_t memFree = 0, memTotal = 0;
		if (cudaMemGetInfo(&memFree, &memTotal) != cudaSuccess) { cudaGetLastError(); return false; }
		const size_t minFree = std::max(keepFree, reserveBytes);
		size_t growable = (memFree > minFree) ? (memFree - minFree) : 0;
		if (deviceShares > 1 && softBudgetBytes > 0)
		{
			size_t budgetRem = (softBudgetBytes > curTotalPool) ? (softBudgetBytes - curTotalPool) : 0;
			if (growable > budgetRem) growable = budgetRem;
		}
		return (poolFree + growable) >= need;
	}

	void deferFree(Alloc *a, cudaStream_t stream = cudaStreamPerThread)
	{
		freeWhenReady(a, stream);
	}

	Alloc* allocCached(size_t requestedSize, cudaStream_t reqStream = cudaStreamPerThread)
	{
		if (!cache || !_h8TcEnabled())
			return alloc(requestedSize, reqStream);
		const size_t cap = h8TcEffectiveCap.load(std::memory_order_relaxed);
		if (cap == 0)
		{
			H8TCache &tc = _h8Mine();
			if (!tc.v.empty())
				_h8CheckFlush(tc);
			return alloc(requestedSize, reqStream);
		}
		const size_t maxBlk = _h8TcMaxBlock();
		const size_t cls = _h8ClassSize(requestedSize);
		if (cls == 0 || cls > maxBlk)
			return alloc(requestedSize, reqStream);

		H8TCache &tc = _h8Mine();
		_h8CheckFlush(tc);
		for (size_t i = tc.v.size(); i > 0; i--)
		{
			H8TCEntry &e = tc.v[i - 1];
			if (e.cls == cls && _sameStream(e.stream, reqStream))
			{
				Alloc *a = e.a;
				tc.bytes -= e.cls;
				e = tc.v.back();
				tc.v.pop_back();
				a->h8stale = true;
				return a;
			}
		}
		Alloc *a = alloc(cls, reqStream);
		if (a != NULL)
		{
			a->h8cls = cls;
			a->h8tid = _h8ThreadToken();
			a->h8stale = false;
		}
		return a;
	}

	void deferFreeCached(Alloc *a, cudaStream_t stream = cudaStreamPerThread, bool keepRecorded = false)
	{
		(void)keepRecorded;
		if (a == NULL)
			return;
		if (!cache || !_h8TcEnabled())
		{
			freeWhenReady(a, stream);
			return;
		}
		const size_t maxBytes = h8TcEffectiveCap.load(std::memory_order_relaxed);
		if (maxBytes == 0)
		{
			H8TCache &tc = _h8Mine();
			if (!tc.v.empty())
				_h8CheckFlush(tc);
			freeWhenReady(a, stream);
			return;
		}
		if (a->h8cls == 0 || a->h8tid != _h8ThreadToken())
		{
			freeWhenReady(a, stream);
			return;
		}
		H8TCache &tc = _h8Mine();
		_h8CheckFlush(tc);
		if (tc.v.size() < 256 && tc.bytes + a->h8cls <= maxBytes)
		{
			H8TCEntry e;
			e.a = a;
			e.stream = stream;
			e.cls = a->h8cls;
			tc.v.push_back(e);
			tc.bytes += e.cls;
			return;
		}
		if (a->h8stale && a->readyEvent != 0)
		{
			ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
			Lock ml(&mutex);
			DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, stream));
			a->h8stale = false;
		}
		freeWhenReady(a, stream);
	}

	// Ultra-low-overhead (~1 ns relaxed atomic load) cross-process pressure poll.
	inline void pollMemoryPressure()
	{
		if (!dynamicMode.load(std::memory_order_acquire))
			return;
		uint64_t cur = pressureShm.current();
		if (cur != localSeenPressureEpoch.load(std::memory_order_relaxed))
			trimIdleSlabs(cur);
	}

	Alloc* alloc(size_t requestedSize, cudaStream_t reqStream = cudaStreamPerThread, bool allowSameStreamReuse = false)
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));

		// Respond to cross-process GPU memory pressure before locking (1 ns fast check)
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t curPress = pressureShm.current();
			if (curPress != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(curPress);
		}

		size_t size = requestedSize;
#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		size += alignmentSize * GUARD_SIZE;
#endif
		if (cache)
		{
			if (size == 0)
				size = alignmentSize;
			size = _alignUp(size, alignmentSize);
		}

		// STRICT RAII LOCK ORDER: gl declared OUTSIDE ml so ~ml() ALWAYS unlocks before ~gl()
		ScopedUnlockableLock gl(&growMutex, /*deferLock=*/true);
		ScopedUnlockableLock ml(&mutex);

		bool polled = false;
		if (!h8Lazy || ((++h8Calls) % h8PollEvery) == 0)
		{
			_freeReadyAllocs();
			polled = true;
		}

#ifdef DUMP_CUSTOM_ALLOCATOR_ACTIVITY
		if (totalSize > 0)
			fprintf(stderr, " %.4f", 100.*(float)size/(float)totalSize);
#endif

		Alloc *newAlloc = NULL;

		if (cache && !dynamicMode.load(std::memory_order_relaxed))
		{
			// ---------------- MODE_STATIC_SLAB ----------------
			Alloc *curAlloc = _findBestFitFree(size);
			if (curAlloc == NULL && !polled)
			{
				_freeReadyAllocs();
				polled = true;
				curAlloc = _findBestFitFree(size);
			}

#ifndef CUSTOM_ALLOCATOR_MEMGUARD
			if (curAlloc == NULL && allowSameStreamReuse)
			{
				Alloc *reused = _tryReuseSameStreamPending(size, reqStream, std::this_thread::get_id());
				if (reused != NULL)
					return reused;
			}
#endif

			if (curAlloc == NULL)
			{
				h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
				ml.unlock();
				_h8FlushMine(_h8Mine());
				ml.lock();
				_freeReadyAllocs();
				curAlloc = _findBestFitFree(size);
			}

			if (curAlloc == NULL)
			{
#ifdef DEBUG_CUDA
				size_t spaceDiff = _getTotalFreeSpace();
#endif
				for (int i = 0; i <= ALLOC_RETRY; i++)
				{
					std::vector<cudaEvent_t> waitEvents;
					waitEvents.reserve(pendingFrees.size());
					for (size_t p = 0; p < pendingFrees.size(); p++)
					{
						Alloc *pa = pendingFrees[p];
						if (!pa->free && pa->freeWhenReady && pa->readyEvent != 0)
							waitEvents.push_back(pa->readyEvent);
					}
					if (!waitEvents.empty())
					{
						{
							SyncWaiterGuard wg(this, ml);
							ml.unlock();
							for (size_t e = 0; e < waitEvents.size(); e++)
								DEBUG_HANDLE_ERROR(cudaEventSynchronize(waitEvents[e]));
							wg.finish();
						}
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
							break;
					}
					else
					{
						ml.unlock();
						usleep(1000);
						ml.lock();
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
							break;
					}
				}
#ifdef DEBUG_CUDA
				spaceDiff = _getTotalFreeSpace() - spaceDiff;
				printf("DEBUG_INFO: Out of memory handled by waiting for unfinished tasks, which freed %lu B.\n", spaceDiff);
#endif
				if (curAlloc == NULL)
				{
					printf("ERROR: CudaCustomAllocator out of memory\n [requestedSpace:             %lu B]\n [largestContinuousFreeSpace: %lu B]\n [totalFreeSpace:             %lu B]\n",
							(unsigned long) size, (unsigned long) _getLargestContinuousFreeSpace(), (unsigned long) _getTotalFreeSpace());
					_printState();
					fflush(stdout);
					ml.unlock();
					CRITICAL(ERRGPUCAOOM);
				}
			}

			newAlloc = _carveFromFreeAlloc(curAlloc, size);
		}
		else if (cache && dynamicMode.load(std::memory_order_relaxed))
		{
			// ---------------- MODE_DYNAMIC_POOL ----------------
			// 1. Fast path (mutex ONLY, zero CUDA driver calls)
			Alloc *curAlloc = _findBestFitFree(size);
			if (curAlloc == NULL && !polled)
			{
				_freeReadyAllocs();
				polled = true;
				curAlloc = _findBestFitFree(size);
			}
			if (curAlloc != NULL)
			{
				newAlloc = _carveFromFreeAlloc(curAlloc, size);
			}
#ifndef CUSTOM_ALLOCATOR_MEMGUARD
			else if (allowSameStreamReuse)
			{
				Alloc *reused = _tryReuseSameStreamPending(size, reqStream, std::this_thread::get_id());
				if (reused != NULL)
					return reused;
			}
#endif

			// 2. Slow path: grow slab / shed idle slabs under pressure / wait on pendingFrees
			if (newAlloc == NULL)
			{
				const PoolClass pcls = _poolClassForSize(size);
				const int maxRetries = (deviceShares > 1) ? 400 : ALLOC_RETRY;
				const int despAttempt = (deviceShares > 1) ? 20 : 1;
				bool prevMallocFailed = false;

				for (int attempt = 0; attempt <= maxRetries && newAlloc == NULL; attempt++)
				{
					// Acquire locks in strict growMutex -> mutex order; flush calling thread's H8TCache first
					ml.unlock();
					if (attempt == 0)
					{
						_h8FlushMine(_h8Mine());
					}
					gl.lock();
					ml.lock();

					_freeReadyAllocs();
					curAlloc = _findBestFitFree(size);
					if (curAlloc != NULL)
					{
						newAlloc = _carveFromFreeAlloc(curAlloc, size);
						ml.unlock();
						gl.unlock();
						break;
					}
#ifndef CUSTOM_ALLOCATOR_MEMGUARD
					if (allowSameStreamReuse)
					{
						Alloc *reused = _tryReuseSameStreamPending(size, reqStream, std::this_thread::get_id());
						if (reused != NULL)
						{
							ml.unlock();
							gl.unlock();
							return reused;
						}
					}
#endif

					// Compute desired new slab size for this pool tier
					size_t targetBytes = size;
					if (pcls == POOL_SMALL)
					{
						size_t geom = SMALL_SLAB_INIT;
						if (smallSlabCount >= 2)
							geom = SMALL_SLAB_MAX;
						else if (smallSlabCount == 1)
							geom = SMALL_SLAB_INIT * 2;
						targetBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
					}
					else if (pcls == POOL_MED)
					{
						size_t geom = (medSlabCount >= 1) ? MED_SLAB_MAX : MED_SLAB_INIT;
						targetBytes = std::max(geom, _alignUp(size, SLAB_MIN_GRAN));
					}
					else // POOL_HUGE
					{
						targetBytes = _roundUpHugeBucket(size);
					}
					targetBytes = _alignUp(targetBytes, alignmentSize);

					const size_t curTotalPool = totalSize;
					const size_t curIdlePool = _getIdleSlabBytes();
					const uint64_t curPress = pressureShm.current();
					const bool peerPressed = (curPress != localSeenPressureEpoch.load(std::memory_order_relaxed));

					// Query VRAM headroom outside mutex (still holding growMutex)
					ml.unlock();
					size_t memFree = 0, memTotal = 0;
					cudaError_t qerr = cudaMemGetInfo(&memFree, &memTotal);
					if (qerr != cudaSuccess)
					{
						gl.unlock();
						HandleError(qerr, __FILE__, __LINE__);
					}
					size_t headroom = (memFree > reserveBytes) ? (memFree - reserveBytes) : 0;

					// Bug C fix — Shrink before shed:
					// When headroom already satisfies `size` (merely smaller than geometric `targetBytes`),
					// clamp `targetBytes` to fit `headroom` and skip slab shedding & h8flushEpoch++!
					if (!prevMallocFailed && !peerPressed && headroom < targetBytes && headroom >= size)
					{
						if (pcls == POOL_HUGE)
						{
							targetBytes = size;
						}
						else
						{
							const size_t shrunk = (headroom / SLAB_MIN_GRAN) * SLAB_MIN_GRAN;
							size_t clamped = std::max(size, std::min(targetBytes, shrunk));
							if (clamped > headroom)
								clamped = std::max(size, (headroom / alignmentSize) * alignmentSize);
							targetBytes = clamped;
						}
					}

					// Pressure-driven shedding ONLY:
					// - Never trim steady-state idle slabs on a solo GPU while headroom is healthy.
					// - Full shed (`shedAll = true`) strictly for prior cudaMalloc OOM (fragmentation)
					//   or cross-process peer pressure.
					// - Deficit-only LRU shed when headroom < size.
					// - Fair trim on shared GPU exceeding fair soft budget with large idle pool.
					const bool needShedAll = prevMallocFailed || peerPressed;
					const bool needDeficitShed = (!needShedAll && headroom < size);
					const bool needFairTrim = (!needShedAll && !needDeficitShed && deviceShares > 1 &&
					                           softBudgetBytes > 0 && curTotalPool > softBudgetBytes &&
					                           curIdlePool > ((size_t)256 << 20));
					const size_t deficit = needDeficitShed
							? ((memFree < reserveBytes) ? (size + (reserveBytes - memFree)) : (size - (memFree - reserveBytes)))
							: 0;
					if (needShedAll || needDeficitShed || needFairTrim)
					{
						if (needShedAll || (needDeficitShed && curIdlePool < deficit))
							h8flushEpoch.fetch_add(1, std::memory_order_relaxed);
						std::vector<Slab*> detached;
						ml.lock();
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
						{
							newAlloc = _carveFromFreeAlloc(curAlloc, size);
							if (peerPressed)
							{
								_detachIdleSlabs(detached, /*shedAll=*/true);
								localSeenPressureEpoch.store(curPress, std::memory_order_relaxed);
							}
							ml.unlock();
							if (!detached.empty())
								_destroyDetachedSlabs(detached);
							gl.unlock();
							break;
						}
						if (needShedAll)
						{
							_detachIdleSlabs(detached, /*shedAll=*/true);
						}
						else if (needDeficitShed)
						{
							const size_t liveIdle = _getIdleSlabBytes();
							const size_t targetIdle = (liveIdle > deficit) ? (liveIdle - deficit) : 0;
							_detachIdleSlabs(detached, /*shedAll=*/false, targetIdle);
						}
						else
						{
							_detachIdleSlabs(detached, /*shedAll=*/false, ((size_t)128 << 20), softBudgetBytes);
						}
						if (peerPressed)
							localSeenPressureEpoch.store(curPress, std::memory_order_relaxed);
						ml.unlock();

						if (!detached.empty())
						{
							_destroyDetachedSlabs(detached);
							qerr = cudaMemGetInfo(&memFree, &memTotal);
							if (qerr != cudaSuccess)
							{
								gl.unlock();
								HandleError(qerr, __FILE__, __LINE__);
							}
							headroom = (memFree > reserveBytes) ? (memFree - reserveBytes) : 0;
						}
					}

					// After giving peers/pendingFrees time to release (despAttempt), allow dipping
					// into heuristic thread-pad reserve down to hardFloorBytes (strictly respecting
					// explicit --free_gpu_memory if set, or DESPERATION_RESERVE = 64 MiB otherwise).
					size_t effHeadroom = headroom;
					if (attempt >= despAttempt && memFree > hardFloorBytes)
					{
						const size_t desp = memFree - hardFloorBytes;
						if (desp > effHeadroom)
							effHeadroom = desp;
					}

					// On prior cudaMalloc OOM (fragmentation), shrink immediately to exact aligned `size`.
					size_t allocBytes = prevMallocFailed ? size : targetBytes;
					if (effHeadroom < allocBytes && effHeadroom >= size)
					{
						if (pcls == POOL_HUGE)
							allocBytes = size;
						else
							allocBytes = std::max(size, (effHeadroom / alignmentSize) * alignmentSize);
					}

					if (effHeadroom >= allocBytes)
					{
						BYTE *rawPtr = NULL;
						cudaError_t merr = cudaMalloc((void**)&rawPtr, allocBytes);
						if (merr == cudaSuccess && rawPtr != NULL)
						{
							Slab *slab = NULL;
							Alloc *root = NULL;
							try
							{
								slab = new Slab();
								root = new Alloc();
							}
							catch (...)
							{
								delete root;
								delete slab;
								cudaFree(rawPtr);
								gl.unlock();
								throw;
							}

							slab->base = rawPtr;
							slab->totalBytes = allocBytes;
							slab->poolClass = pcls;
							slab->activeAllocs = 0;
							slab->freeBytes = allocBytes;
							slab->lastUsedEpoch = 0;

							root->ownerSlab = slab;
							root->ptr = rawPtr;
							root->size = allocBytes;
							root->free = true;
							slab->first = root;

							// Insert new slab AND carve caller's Alloc in the SAME mutex critical section (no steal race!)
							ml.lock();
							try
							{
								slabs.push_back(slab);
							}
							catch (...)
							{
								ml.unlock();
								delete root;
								delete slab;
								cudaFree(rawPtr);
								gl.unlock();
								throw;
							}
							totalSize += allocBytes;
							if (totalSize > i103PeakSize) i103PeakSize = totalSize;
							if (pcls == POOL_SMALL)
								smallSlabCount++;
							else if (pcls == POOL_MED)
								medSlabCount++;
							newAlloc = _carveFromFreeAlloc(root, size);
							ml.unlock();
							gl.unlock();
							break;
						}
						else if (merr == cudaErrorMemoryAllocation)
						{
							cudaGetLastError();
							prevMallocFailed = true;
							localSeenPressureEpoch.store(pressureShm.bump(), std::memory_order_relaxed);
						}
						else
						{
							gl.unlock();
							HandleError(merr, __FILE__, __LINE__);
						}
					}
					else
					{
						// Notify peer MPI ranks sharing this GPU to shed idle slabs
						localSeenPressureEpoch.store(pressureShm.bump(), std::memory_order_relaxed);
					}

					// Release growMutex BEFORE sleeping/syncing so sibling threads can proceed and free
					gl.unlock();
					ml.lock();

					std::vector<cudaEvent_t> waitEvents;
					waitEvents.reserve(pendingFrees.size());
					for (size_t p = 0; p < pendingFrees.size(); p++)
					{
						Alloc *pa = pendingFrees[p];
						if (!pa->free && pa->freeWhenReady && pa->readyEvent != 0)
							waitEvents.push_back(pa->readyEvent);
					}
					if (!waitEvents.empty())
					{
						{
							SyncWaiterGuard wg(this, ml);
							ml.unlock();
							for (size_t e = 0; e < waitEvents.size(); e++)
								DEBUG_HANDLE_ERROR(cudaEventSynchronize(waitEvents[e]));
							wg.finish();
						}
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
						{
							newAlloc = _carveFromFreeAlloc(curAlloc, size);
							break;
						}
					}
					else
					{
						ml.unlock();
						if (deviceShares > 1)
						{
							// Adaptive backoff across ~5.5s so sibling MPI ranks finish in-flight work/CPU prep
							const unsigned sleepUs = (attempt < 50) ? 1000u : ((attempt < 150) ? 5000u : 20000u);
							usleep(sleepUs);
						}
						else
						{
							usleep(1000u);
						}
						ml.lock();
						_freeReadyAllocs();
						curAlloc = _findBestFitFree(size);
						if (curAlloc != NULL)
						{
							newAlloc = _carveFromFreeAlloc(curAlloc, size);
							break;
						}
					}
				}

				if (newAlloc == NULL)
				{
					size_t memFree = 0, memTotal = 0;
					cudaMemGetInfo(&memFree, &memTotal);
					printf("ERROR: CudaCustomAllocator (dynamic pool) out of memory\n"
					       " [requestedSpace:             %lu B]\n"
					       " [largestContinuousFreeSpace: %lu B]\n"
					       " [totalPoolFreeSpace:         %lu B]\n"
					       " [totalPoolAllocated:         %lu B]\n"
					       " [cudaMemGetInfo free/total:  %lu / %lu B]\n"
					       " [reserveBytes / hardReserve: %lu B / %d]\n",
							(unsigned long) size,
							(unsigned long) _getLargestContinuousFreeSpace(),
							(unsigned long) _getTotalFreeSpace(),
							(unsigned long) totalSize,
							(unsigned long) memFree,
							(unsigned long) memTotal,
							(unsigned long) reserveBytes,
							hardReserve ? 1 : 0);
					_printState();
					fflush(stdout);
					ml.unlock();
					CRITICAL(ERRGPUCAOOM);
				}
			}
		}
		else
		{
			// ---------------- MODE_UNCACHED ----------------
			newAlloc = new Alloc();
			newAlloc->size = size;
			newAlloc->free = false;
			DEBUG_HANDLE_ERROR(cudaMalloc((void**)&(newAlloc->ptr), size));

			newAlloc->next = first;
			if (first != NULL)
				first->prev = newAlloc;
			first = newAlloc;
		}

#ifdef CUSTOM_ALLOCATOR_MEMGUARD
		ml.unlock();
		newAlloc->backtraceSize = backtrace(newAlloc->backtrace, 20);
		newAlloc->guardPtr = newAlloc->ptr + requestedSize;
		newAlloc->guardCount = size - requestedSize;
		if (newAlloc->guardCount > 0)
		{
			cudaStream_t stream = 0;
			CudaShortcuts::memInit<BYTE>(newAlloc->guardPtr, GUARD_VALUE, newAlloc->guardCount, stream);
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
		}
#endif

		return newAlloc;
	};

	~CudaCustomAllocator()
	{
		{
			std::lock_guard<std::mutex> rg(_h8GlobalRegMutex());
			for (size_t i = 0; i < h8RegisteredCaches.size(); i++)
			{
				H8TCache *c = h8RegisteredCaches[i];
				// Signal owning thread via atomic release; never mutate c->v/c->bytes cross-thread
				c->owner.store(NULL, std::memory_order_release);
			}
			h8RegisteredCaches.clear();
		}
		h8gen.store(_nextH8Gen(), std::memory_order_release);
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		{
			Lock gl(&growMutex);
			Lock ml(&mutex);
			dynamicMode.store(false, std::memory_order_release);
			_clear();
			_drainDeferredEvents();
			for (size_t i = 0; i < eventPool.size(); i++)
				cudaEventDestroy(eventPool[i]);
			eventPool.clear();
			pressureShm.detach();
		}
		{
			Lock hml(&hostMutex);
			_clearHostPool();
		}
		omp_destroy_lock(&growMutex);
		omp_destroy_lock(&mutex);
		omp_destroy_lock(&hostMutex);
	}

	//Thread-safe wrapper functions

	void markReadyEvent(Alloc* a, cudaStream_t stream = cudaStreamPerThread)
	{
		if (a == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		Lock ml(&mutex);
		if (a->readyEvent == 0)
			a->readyEvent = _acquireEvent();
		DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, stream));
		a->h8stale = false;
		a->ownerStream = stream;
		a->ownerThread = std::this_thread::get_id();
	}

	void freeWhenReady(Alloc* a, cudaStream_t stream = cudaStreamPerThread)
	{
		if (a == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		{
			Lock ml(&mutex);
			if (a->free)
				return;
			if (a->readyEvent == 0 || a->h8stale)
			{
				if (a->readyEvent == 0)
					a->readyEvent = _acquireEvent();
				DEBUG_HANDLE_ERROR(h7s7EventRecord(a->readyEvent, stream));
				a->h8stale = false;
				a->ownerStream = stream;
				a->ownerThread = std::this_thread::get_id();
			}
			a->freeWhenReady = true;
			if (!a->inPendingList)
			{
				a->inPendingList = true;
				pendingFrees.push_back(a);
			}
		}
		// Ultra-fast 1-ns cross-process pressure check outside mutex
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t cur = pressureShm.current();
			if (cur != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(cur);
		}
	}

	void free(Alloc* a)
	{
		if (a == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		{
			Lock ml(&mutex);
			_free(a);
		}
		if (dynamicMode.load(std::memory_order_acquire))
		{
			uint64_t cur = pressureShm.current();
			if (cur != localSeenPressureEpoch.load(std::memory_order_relaxed))
				trimIdleSlabs(cur);
		}
	}

	// Pooled pinned host allocator (returns NULL if oversized or pool capped -> caller falls back to posix_memalign)
	void* hostAlloc(size_t bytes, bool &isPinned, size_t &allocBytes)
	{
		isPinned = false;
		allocBytes = 0;
		if (bytes == 0 || bytes > HOST_POOL_MAX_BLOCK)
			return NULL;

		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		size_t bucketBytes = 0;
		const size_t b = _hostBucketIndex(bytes, bucketBytes);

		ScopedUnlockableLock hml(&hostMutex);
		_reclaimReadyHostAllocs();

		if (!hostFreeBuckets[b].empty())
		{
			void *p = hostFreeBuckets[b].back();
			hostFreeBuckets[b].pop_back();
			isPinned = true;
			allocBytes = bucketBytes;
			return p;
		}

		if (hostPoolBytes + bucketBytes > HOST_POOL_MAX_TOTAL)
			return NULL;
		// Reserve budget before releasing lock to call cudaHostAlloc
		hostPoolBytes += bucketBytes;
		hml.unlock();

		void *p = NULL;
		cudaError_t err = cudaHostAlloc(&p, bucketBytes, cudaHostAllocDefault);
		if (err != cudaSuccess || p == NULL)
		{
			// Clear sticky error and return budget; caller falls back to posix_memalign
			cudaGetLastError();
			hml.lock();
			hostPoolBytes -= bucketBytes;
			return NULL;
		}

		isPinned = true;
		allocBytes = bucketBytes;
		return p;
	}

	// Deferred host-pinned free: buffer is NEVER recycled until stream event completes (cudaEventQuery == cudaSuccess)
	void hostFreeWhenReady(void *ptr, size_t allocBytes, cudaStream_t stream)
	{
		if (ptr == NULL)
			return;
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		size_t bucketBytes = 0;
		const size_t b = _hostBucketIndex(allocBytes, bucketBytes);

		Lock hml(&hostMutex);
		cudaEvent_t ev = _acquireHostEvent();
		DEBUG_HANDLE_ERROR(h7s7EventRecord(ev, stream));
		HostPendingFree hpf;
		hpf.ptr = ptr;
		hpf.bucketIdx = b;
		hpf.ev = ev;
		hostPendingFrees.push_back(hpf);
	}

	void syncReadyEvents()
	{
		_h8FlushMine(_h8Mine());
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		Lock ml(&mutex);
		_syncReadyEvents();
	}

	void freeReadyAllocs()
	{
		_h8FlushMine(_h8Mine());
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		Lock ml(&mutex);
		_freeReadyAllocs();
	}

	size_t getTotalFreeSpace()
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		Lock ml(&mutex);
		return _getTotalFreeSpace();
	}

	size_t getTotalUsedSpace()
	{
		Lock ml(&mutex);
		return _getTotalUsedSpace();
	}

	size_t getNumberOfAllocs()
	{
		Lock ml(&mutex);
		return _getNumberOfAllocs();
	}

	size_t getLargestContinuousFreeSpace()
	{
		ScopedCudaDevice devGuard(deviceId.load(std::memory_order_relaxed));
		Lock ml(&mutex);
		return _getLargestContinuousFreeSpace();
	}

	void printState()
	{
		Lock ml(&mutex);
		_printState();
	}
};
//

#endif
