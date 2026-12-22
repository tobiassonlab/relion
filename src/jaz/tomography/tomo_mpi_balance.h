#ifndef RELION_TOMO_MPI_BALANCE_H
#define RELION_TOMO_MPI_BALANCE_H

#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <src/error.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#include <src/jaz/util/log.h>

namespace relion_tomo
{

// STA-5: Tomogram MPI load-balancing runtime mode:
//   0 = Stock RELION static splitEvenly / divide_equally (also forced when RELION_STOCK_PARITY=1)
//   1 = Weighted LPT + deadlock-free intra-node MPI_Win_allocate_shared dynamic work-stealing (default)
//   2 = Static Weighted LPT + verbose per-rank work-balance diagnostic & exactness verification
inline int tomoMpiBalanceMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_MPI_BALANCE", 1);
	return mode;
}

struct WeightedWorkItem
{
	int id;
	uint64_t weight;
};

// Deterministic Longest Processing Time (LPT) ordering: weight DESC, id ASC.
inline std::vector<WeightedWorkItem> sortWorkItemsLpt(
		const std::vector<WeightedWorkItem>& items)
{
	std::vector<WeightedWorkItem> sorted = items;
	std::sort(sorted.begin(), sorted.end(),
			[](const WeightedWorkItem& a, const WeightedWorkItem& b)
			{
				if (a.weight != b.weight) return a.weight > b.weight;
				return a.id < b.id;
			});
	return sorted;
}

// Greedy Weighted LPT static partitioner into `bucket_count` buckets.
// Sorts items by (weight DESC, id ASC) and assigns each item to the bucket with
// minimum (bucket_weight, bucket_count, bucket_id).
inline std::vector<std::vector<int>> partitionWeightedLpt(
		const std::vector<WeightedWorkItem>& items,
		int bucket_count,
		std::vector<uint64_t>* out_bucket_weights = nullptr)
{
	const int nb = std::max(1, bucket_count);
	std::vector<std::vector<int>> buckets(static_cast<size_t>(nb));
	std::vector<uint64_t> bucket_weight(static_cast<size_t>(nb), 0ULL);
	std::vector<size_t> bucket_size(static_cast<size_t>(nb), 0ULL);

	const std::vector<WeightedWorkItem> sorted = sortWorkItemsLpt(items);

	for (const WeightedWorkItem& item : sorted)
	{
		int best = 0;
		for (int b = 1; b < nb; b++)
		{
			if (bucket_weight[b] < bucket_weight[best] ||
			    (bucket_weight[b] == bucket_weight[best] &&
			     (bucket_size[b] < bucket_size[best] ||
			      (bucket_size[b] == bucket_size[best] && b < best))))
			{
				best = b;
			}
		}
		buckets[best].push_back(item.id);
		bucket_weight[best] += item.weight;
		bucket_size[best] += 1;
	}

	if (out_bucket_weights != nullptr)
	{
		*out_bucket_weights = std::move(bucket_weight);
	}
	return buckets;
}

namespace detail
{

// Exact comparison of (a_num / a_den) < (b_num / b_den) for non-negative integers with den > 0.
inline bool ratioLess(uint64_t a_num, uint64_t a_den, uint64_t b_num, uint64_t b_den)
{
#ifdef __SIZEOF_INT128__
	return (static_cast<unsigned __int128>(a_num) * static_cast<unsigned __int128>(b_den)) <
	       (static_cast<unsigned __int128>(b_num) * static_cast<unsigned __int128>(a_den));
#else
	const long double lhs = static_cast<long double>(a_num) * static_cast<long double>(b_den);
	const long double rhs = static_cast<long double>(b_num) * static_cast<long double>(a_den);
	return lhs < rhs;
#endif
}

inline bool ratioEqual(uint64_t a_num, uint64_t a_den, uint64_t b_num, uint64_t b_den)
{
#ifdef __SIZEOF_INT128__
	return (static_cast<unsigned __int128>(a_num) * static_cast<unsigned __int128>(b_den)) ==
	       (static_cast<unsigned __int128>(b_num) * static_cast<unsigned __int128>(a_den));
#else
	return !ratioLess(a_num, a_den, b_num, b_den) && !ratioLess(b_num, b_den, a_num, a_den);
#endif
}

} // namespace detail

// Deadlock-free intra-node dynamic work-stealing queue backed by an MPI-3 shared-memory
// window (`MPI_Win_allocate_shared`) and hardware atomic fetch-add (`__atomic_fetch_add`).
// - Requires ZERO MPI passive-target progress threads and works cleanly in MPI_THREAD_SINGLE.
// - Single-node common case: all ranks share the full LPT-sorted worklist.
// - Multi-node case: statically partitions the LPT-sorted worklist across node groups
//   proportionally to each node's rank count (Weighted LPT), then dynamically steals within
//   each node's shared-memory communicator.
// - Handles n_todo == 0 and n_todo < world_size cleanly; idle ranks exit immediately and
//   still participate in every post-loop barrier / collective.
class TomoMpiWorkQueue
{
	public:
		TomoMpiWorkQueue(const std::vector<WeightedWorkItem>& items, MPI_Comm world_comm)
			: world_comm_(world_comm),
			  shm_comm_(MPI_COMM_NULL),
			  win_(MPI_WIN_NULL),
			  counter_ptr_(nullptr),
			  world_rank_(0),
			  world_size_(1),
			  shm_rank_(0),
			  shm_size_(1),
			  node_id_(0),
			  num_nodes_(1),
			  total_items_(items.size())
		{
			MPI_Comm_rank(world_comm_, &world_rank_);
			MPI_Comm_size(world_comm_, &world_size_);

			const std::vector<WeightedWorkItem> sorted = sortWorkItemsLpt(items);

			MPI_Comm_split_type(world_comm_, MPI_COMM_TYPE_SHARED, world_rank_, MPI_INFO_NULL, &shm_comm_);
			MPI_Comm_rank(shm_comm_, &shm_rank_);
			MPI_Comm_size(shm_comm_, &shm_size_);

			if (shm_size_ == world_size_)
			{
				node_id_ = 0;
				num_nodes_ = 1;
				node_items_ = sorted;
			}
			else
			{
				// Discover deterministic node topology across world_comm
				int my_leader_world_rank = (shm_rank_ == 0) ? world_rank_ : 0;
				MPI_Bcast(&my_leader_world_rank, 1, MPI_INT, 0, shm_comm_);

				std::vector<int> all_leaders(static_cast<size_t>(world_size_), 0);
				MPI_Allgather(&my_leader_world_rank, 1, MPI_INT,
				              all_leaders.data(), 1, MPI_INT, world_comm_);

				std::vector<int> unique_leaders = all_leaders;
				std::sort(unique_leaders.begin(), unique_leaders.end());
				unique_leaders.erase(std::unique(unique_leaders.begin(), unique_leaders.end()),
				                     unique_leaders.end());

				num_nodes_ = static_cast<int>(unique_leaders.size());
				node_id_ = static_cast<int>(
						std::lower_bound(unique_leaders.begin(), unique_leaders.end(), my_leader_world_rank)
						- unique_leaders.begin());

				std::vector<uint64_t> node_ranks(static_cast<size_t>(num_nodes_), 0ULL);
				for (int r = 0; r < world_size_; r++)
				{
					const int nid = static_cast<int>(
							std::lower_bound(unique_leaders.begin(), unique_leaders.end(), all_leaders[r])
							- unique_leaders.begin());
					node_ranks[static_cast<size_t>(nid)] += 1ULL;
				}

				// Static Weighted LPT across node groups proportional to node rank counts.
				// Items remain in descending LPT order within each node's sub-worklist.
				std::vector<uint64_t> node_weight(static_cast<size_t>(num_nodes_), 0ULL);
				std::vector<uint64_t> node_count(static_cast<size_t>(num_nodes_), 0ULL);

				for (const WeightedWorkItem& item : sorted)
				{
					int best = 0;
					for (int n = 1; n < num_nodes_; n++)
					{
						const uint64_t wn = node_weight[static_cast<size_t>(n)];
						const uint64_t rn = std::max<uint64_t>(1ULL, node_ranks[static_cast<size_t>(n)]);
						const uint64_t wb = node_weight[static_cast<size_t>(best)];
						const uint64_t rb = std::max<uint64_t>(1ULL, node_ranks[static_cast<size_t>(best)]);

						if (detail::ratioLess(wn, rn, wb, rb))
						{
							best = n;
						}
						else if (detail::ratioEqual(wn, rn, wb, rb))
						{
							const uint64_t cn = node_count[static_cast<size_t>(n)];
							const uint64_t cb = node_count[static_cast<size_t>(best)];
							if (detail::ratioLess(cn, rn, cb, rb))
							{
								best = n;
							}
						}
					}

					node_weight[static_cast<size_t>(best)] += item.weight;
					node_count[static_cast<size_t>(best)] += 1ULL;
					if (best == node_id_)
					{
						node_items_.push_back(item);
					}
				}
			}

			// Allocate a 1-int shared counter on shm_rank == 0 and query its pointer on all intra-node ranks.
			int* local_ptr = nullptr;
			const MPI_Aint local_bytes = (shm_rank_ == 0)
					? static_cast<MPI_Aint>(sizeof(int))
					: static_cast<MPI_Aint>(0);
			const int alloc_rc = MPI_Win_allocate_shared(
					local_bytes,
					static_cast<int>(sizeof(int)),
					MPI_INFO_NULL,
					shm_comm_,
					&local_ptr,
					&win_);
			if (alloc_rc != MPI_SUCCESS)
			{
				if (shm_comm_ != MPI_COMM_NULL)
				{
					MPI_Comm_free(&shm_comm_);
					shm_comm_ = MPI_COMM_NULL;
				}
				REPORT_ERROR("TomoMpiWorkQueue: MPI_Win_allocate_shared failed.");
			}

			MPI_Aint queried_size = 0;
			int disp_unit = 0;
			void* base_ptr = nullptr;
			const int query_rc = MPI_Win_shared_query(win_, 0, &queried_size, &disp_unit, &base_ptr);
			if (query_rc != MPI_SUCCESS || base_ptr == nullptr || queried_size < static_cast<MPI_Aint>(sizeof(int)))
			{
				close(false);
				REPORT_ERROR("TomoMpiWorkQueue: MPI_Win_shared_query failed.");
			}

			counter_ptr_ = static_cast<int*>(base_ptr);
			if (shm_rank_ == 0)
			{
				__atomic_store_n(counter_ptr_, 0, __ATOMIC_SEQ_CST);
			}
			MPI_Barrier(shm_comm_);
		}

		TomoMpiWorkQueue(const TomoMpiWorkQueue&) = delete;
		TomoMpiWorkQueue& operator=(const TomoMpiWorkQueue&) = delete;

		~TomoMpiWorkQueue()
		{
			// Avoid barrier hang if unwinding due to an active exception on a subset of ranks.
			close(std::uncaught_exceptions() == 0);
		}

		// Atomically claim the next work item for this node.
		// Returns true and sets `out_item_id` (and optional `out_queue_idx` in [0, nodeItemCount()))
		// while work remains; returns false immediately once exhausted (including when empty).
		bool next(int& out_item_id, int* out_queue_idx = nullptr)
		{
			if (counter_ptr_ == nullptr || node_items_.empty())
			{
				return false;
			}
			const int idx = __atomic_fetch_add(counter_ptr_, 1, __ATOMIC_SEQ_CST);
			if (idx < 0 || static_cast<size_t>(idx) >= node_items_.size())
			{
				return false;
			}
			out_item_id = node_items_[static_cast<size_t>(idx)].id;
			if (out_queue_idx != nullptr)
			{
				*out_queue_idx = idx;
			}
			return true;
		}

		// Synchronize intra-node ranks and release shared-memory window and communicator.
		void close(bool do_barrier = true)
		{
			if (win_ != MPI_WIN_NULL)
			{
				if (do_barrier && shm_comm_ != MPI_COMM_NULL)
				{
					MPI_Barrier(shm_comm_);
				}
				MPI_Win_free(&win_);
				win_ = MPI_WIN_NULL;
				counter_ptr_ = nullptr;
			}
			if (shm_comm_ != MPI_COMM_NULL)
			{
				MPI_Comm_free(&shm_comm_);
				shm_comm_ = MPI_COMM_NULL;
			}
		}

		size_t totalItemCount() const { return total_items_; }
		size_t nodeItemCount() const { return node_items_.size(); }
		int numNodes() const { return num_nodes_; }
		int nodeId() const { return node_id_; }
		int shmSize() const { return shm_size_; }

	private:
		MPI_Comm world_comm_;
		MPI_Comm shm_comm_;
		MPI_Win win_;
		int* counter_ptr_;
		int world_rank_;
		int world_size_;
		int shm_rank_;
		int shm_size_;
		int node_id_;
		int num_nodes_;
		size_t total_items_;
		std::vector<WeightedWorkItem> node_items_;
};

// Print per-rank work-balance diagnostic for RELION_TOMO_MPI_BALANCE=2 (call on rank 0).
inline void logMpiLptBalanceDiagnostic(
		const char* prog_name,
		const std::vector<std::vector<int>>& buckets,
		const std::vector<uint64_t>& bucket_weights,
		size_t total_todo,
		uint64_t total_weight)
{
	const int nr_ranks = static_cast<int>(buckets.size());
	uint64_t min_w = (nr_ranks > 0) ? bucket_weights[0] : 0ULL;
	uint64_t max_w = 0ULL;
	for (int r = 0; r < nr_ranks; r++)
	{
		if (bucket_weights[r] < min_w) min_w = bucket_weights[r];
		if (bucket_weights[r] > max_w) max_w = bucket_weights[r];
	}
	const double avg_w = (nr_ranks > 0)
			? (static_cast<double>(total_weight) / static_cast<double>(nr_ranks))
			: 0.0;
	const double ratio = (avg_w > 0.0) ? (static_cast<double>(max_w) / avg_w) : 1.0;

	std::ostringstream hdr;
	hdr << prog_name << " [RELION_TOMO_MPI_BALANCE=2]: Static Weighted LPT across "
	    << nr_ranks << " ranks (" << total_todo << " todo tomograms, total_weight=" << total_weight
	    << ", min_w=" << min_w << ", max_w=" << max_w
	    << ", max/avg=" << std::fixed << std::setprecision(3) << ratio << ")";
	Log::print(hdr.str());

	for (int r = 0; r < nr_ranks; r++)
	{
		std::ostringstream oss;
		oss << "  Rank " << r << ": " << buckets[r].size()
		    << " tomograms, weight=" << bucket_weights[r];
		Log::print(oss.str());
	}
}

// Verify across `comm` via MPI_Allreduce(MPI_SUM) that every index in `todo_ids`
// was processed by EXACTLY 1 rank (and no other index in [0, total_domain_size) was processed).
// Fails loudly via REPORT_ERROR_STR if any mismatch is detected.
inline void verifyMpiTodoExactOnce(
		const std::vector<int>& todo_ids,
		const std::vector<int>& local_processed_ids,
		int total_domain_size,
		const char* prog_name,
		MPI_Comm comm,
		bool verbose_rank0)
{
	const int dom = std::max(0, total_domain_size);
	std::vector<int> local_hits(static_cast<size_t>(dom), 0);
	std::vector<int> global_hits(static_cast<size_t>(dom), 0);

	for (int id : local_processed_ids)
	{
		if (id < 0 || id >= dom)
		{
			REPORT_ERROR_STR(prog_name << " [RELION_TOMO_MPI_BALANCE=2]: processed out-of-range tomogram index "
					<< id << " (domain size " << dom << ")");
		}
		local_hits[static_cast<size_t>(id)] += 1;
	}

	if (dom > 0)
	{
		MPI_Allreduce(local_hits.data(), global_hits.data(), dom, MPI_INT, MPI_SUM, comm);
	}

	std::vector<char> expected(static_cast<size_t>(dom), 0);
	for (int id : todo_ids)
	{
		if (id < 0 || id >= dom)
		{
			REPORT_ERROR_STR(prog_name << " [RELION_TOMO_MPI_BALANCE=2]: todo tomogram index "
					<< id << " out of range (domain size " << dom << ")");
		}
		expected[static_cast<size_t>(id)] = 1;
	}

	int bad_count = 0;
	int first_bad_id = -1;
	int first_bad_expected = 0;
	int first_bad_got = 0;
	for (int id = 0; id < dom; id++)
	{
		const int exp_hits = expected[static_cast<size_t>(id)] ? 1 : 0;
		const int got_hits = global_hits[static_cast<size_t>(id)];
		if (got_hits != exp_hits)
		{
			bad_count++;
			if (first_bad_id < 0)
			{
				first_bad_id = id;
				first_bad_expected = exp_hits;
				first_bad_got = got_hits;
			}
		}
	}

	if (bad_count > 0)
	{
		REPORT_ERROR_STR(prog_name << " [RELION_TOMO_MPI_BALANCE=2]: exactness verification FAILED ("
				<< bad_count << " mismatches; first mismatch at tomogram index " << first_bad_id
				<< ": expected hit_count=" << first_bad_expected
				<< ", got hit_count=" << first_bad_got << ")");
	}

	if (verbose_rank0)
	{
		std::ostringstream oss;
		oss << prog_name << " [RELION_TOMO_MPI_BALANCE=2]: exactness verification PASSED ("
		    << todo_ids.size() << " todo tomograms each processed by exactly 1 rank).";
		Log::print(oss.str());
	}
}

} // namespace relion_tomo

#endif // RELION_TOMO_MPI_BALANCE_H
