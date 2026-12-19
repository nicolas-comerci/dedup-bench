
/**
 * @file cdcz_chunking.cpp
 * @author NicolasComerci
 * @brief Implementations for cdcz chunking technique
 * @version 0.1
 * @date 2026-7-20
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "cdcz_chunking.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include <immintrin.h>

#include "aligned_alloc.hpp"
#include "compiler_compat.hpp"
#include "config_error.hpp"
#include "gear_common.hpp"
#include "memory_stream.hpp"

extern bool disable_hashing;

Cdcz_Chunking::Cdcz_Chunking(const Config& config) {
    min_block_size = config.get_gear_min_block_size();
    max_block_size = config.get_gear_max_block_size();
    avg_block_size = config.get_gear_avg_block_size();

    int number_of_ones = log2(avg_block_size);

    // to produce chunks that are 8KB. Using the
    // formula log2(8192) = 13, we can use a mask with the 13 most-significant
    // bits set to 1
    mask = 0x0000000000000000;
    for (int i = 0; i < 64; i++) {
        if (number_of_ones-- >= 0) {
            mask += 1;
        }
        mask = mask << 1;
    }

    simd_mode = config.get_simd_mode();
	use_64bit_gear = config.get_use_64bit_gear();
	if (use_64bit_gear) {
		throw ConfigError("64-bit Gear is unsupported for CDCZ");
	}
	optimization_level = config.get_sscdc_optimization_level();
}


#define GEAR_HASHLEN 32

static constexpr uint64_t CDCZ_WINDOW_SIZE = 1ull << 30;

struct CdczWindowLayout {
	uint64_t window_bytes;
	uint64_t bytes_per_lane_without_overlap;
	uint64_t bytes_per_lane;
};

static CdczWindowLayout make_cdcz_window_layout(
		uint64_t bytes_available, uint32_t lane_count) {
	assert(bytes_available <= CDCZ_WINDOW_SIZE);
	assert(bytes_available > GEAR_HASHLEN);
	assert(lane_count > 0);

	const uint64_t requested_window_bytes =
		std::min<uint64_t>(CDCZ_WINDOW_SIZE, bytes_available);
	const uint64_t bytes_per_lane_without_overlap =
		(((requested_window_bytes - GEAR_HASHLEN) / lane_count) /
			GEAR_HASHLEN) * GEAR_HASHLEN;
	const uint64_t bytes_per_lane =
		bytes_per_lane_without_overlap + GEAR_HASHLEN;
	const uint64_t window_bytes =
		(bytes_per_lane_without_overlap * lane_count) + GEAR_HASHLEN;
	return {window_bytes, bytes_per_lane_without_overlap, bytes_per_lane};
}

enum CutPointCandidateType : uint8_t {
	HARD_CUT_MASK,  // Satisfied harder mask before average size (FastCDC normalized chunking)
	EASY_CUT_MASK,  // Satisfied easier mask after average size (FastCDC normalized chunking)
	SUPERCDC_BACKUP_MASK,  // Satisfied SuperCDC backup mask because no other mask worked
	MAX_SIZE,  // Forcibly cut because the data size reached the chunk max allowed size
	EOF_CUT  // Forcibly cut because the data span reached its EOF
  };

struct CutPointCandidate {
	CutPointCandidateType type;
	uint64_t offset;
};

class LaneCandidateResults {
public:
	void reset(uint64_t lane_start, uint64_t lane_span,
			uint64_t expected_candidates) {
		clear_and_release();
		lane_start_ = lane_start;
		lane_span_ = lane_span;
		const uint64_t word_count = (lane_span + 63) / 64;
		const uint64_t dense_bytes = word_count * sizeof(uint64_t) * 2;
		const uint64_t threshold_bytes = dense_bytes + dense_bytes / 4;
		sparse_limit_ = std::max<uint64_t>(1,
			threshold_bytes / sizeof(CutPointCandidate));
		reserve_sparse(std::min(expected_candidates, sparse_limit_));
	}

	bool empty() const {
		return candidate_count_ == 0;
	}

	const CutPointCandidate& back() const {
		assert(!empty());
		return last_candidate_;
	}

	void push_back(CutPointCandidate candidate) {
		assert(candidate.offset >= lane_start_);
		assert(candidate.offset - lane_start_ < lane_span_);
		assert(empty() || candidate.offset > last_candidate_.offset);

		if (!dense_ && sparse_.size() >= sparse_limit_) {
			convert_to_dense();
		}
		if (dense_) {
			set_dense(candidate);
		}
		else {
			if (sparse_.size() == sparse_.capacity()) {
				const uint64_t doubled_capacity = sparse_.capacity() == 0
					? 1 : sparse_.capacity() * 2;
				reserve_sparse(std::min(sparse_limit_, doubled_capacity));
			}
			sparse_.push_back(candidate);
		}
		last_candidate_ = candidate;
		candidate_count_++;
	}

	template<typename Consumer>
	void for_each(const Consumer& consumer) const {
		if (!dense_) {
			for (const auto& candidate : sparse_) {
				consumer(candidate);
			}
			return;
		}

		for (uint64_t word_i = 0; word_i < low_bits_.size(); word_i++) {
			uint64_t candidates = low_bits_[word_i] | high_bits_[word_i];
			while (candidates != 0) {
				const uint32_t bit = trailing_zero_count(candidates);
				const uint64_t bit_mask = 1ull << bit;
				const bool low = (low_bits_[word_i] & bit_mask) != 0;
				const bool high = (high_bits_[word_i] & bit_mask) != 0;
				const CutPointCandidateType type = low && high
					? CutPointCandidateType::MAX_SIZE
					: (low ? CutPointCandidateType::HARD_CUT_MASK
						: CutPointCandidateType::EASY_CUT_MASK);
				consumer(CutPointCandidate{
					type, lane_start_ + word_i * 64 + bit});
				candidates &= candidates - 1;
			}
		}
	}

	void clear_and_release() {
		std::vector<CutPointCandidate>().swap(sparse_);
		std::vector<uint64_t>().swap(low_bits_);
		std::vector<uint64_t>().swap(high_bits_);
		dense_ = false;
		candidate_count_ = 0;
	}

private:
	static uint32_t trailing_zero_count(uint64_t value) {
		assert(value != 0);
#if defined(_MSC_VER) && defined(_M_X64)
		unsigned long index;
		_BitScanForward64(&index, value);
		return static_cast<uint32_t>(index);
#elif defined(__GNUC__) || defined(__clang__)
		return static_cast<uint32_t>(__builtin_ctzll(value));
#else
		uint32_t count = 0;
		while ((value & 1) == 0) {
			value >>= 1;
			count++;
		}
		return count;
#endif
	}

	void reserve_sparse(uint64_t capacity) {
		if (capacity > sparse_.capacity()) {
			sparse_.reserve(static_cast<std::size_t>(capacity));
		}
	}

	void set_dense(const CutPointCandidate& candidate) {
		const uint64_t relative_offset = candidate.offset - lane_start_;
		const uint64_t word_i = relative_offset / 64;
		const uint64_t bit_mask = 1ull << (relative_offset % 64);
		low_bits_[word_i] &= ~bit_mask;
		high_bits_[word_i] &= ~bit_mask;
		switch (candidate.type) {
			case CutPointCandidateType::HARD_CUT_MASK:
				low_bits_[word_i] |= bit_mask;
				break;
			case CutPointCandidateType::EASY_CUT_MASK:
				high_bits_[word_i] |= bit_mask;
				break;
			default:
				// Backup, maximum-size, and EOF cuts are all unconditional
				// when lane results are consumed, so they share code 11.
				low_bits_[word_i] |= bit_mask;
				high_bits_[word_i] |= bit_mask;
				break;
		}
	}

	void convert_to_dense() {
		const uint64_t word_count = (lane_span_ + 63) / 64;
		low_bits_.assign(word_count, 0);
		high_bits_.assign(word_count, 0);
		for (const auto& candidate : sparse_) {
			set_dense(candidate);
		}
		std::vector<CutPointCandidate>().swap(sparse_);
		dense_ = true;
	}

	std::vector<CutPointCandidate> sparse_;
	std::vector<uint64_t> low_bits_;
	std::vector<uint64_t> high_bits_;
	uint64_t lane_start_ = 0;
	uint64_t lane_span_ = 0;
	uint64_t sparse_limit_ = 1;
	uint64_t candidate_count_ = 0;
	CutPointCandidate last_candidate_{};
	bool dense_ = false;
};

struct CdczMasks {
	uint32_t hard;
	uint32_t easy;
	uint32_t backup;
};

static CdczMasks make_level_one_masks(uint32_t high_average_mask, uint64_t avg_block_size) {
	const int mask_bits = static_cast<int>(std::round(std::log2(avg_block_size)));
	const uint32_t average_mask = high_average_mask >> (32 - mask_bits);
	const uint32_t hard_mask = (average_mask << 1) | 1u;
	const uint32_t easy_mask = average_mask >> 1;
	return {hard_mask, easy_mask, easy_mask >> 1};
}

// Bytes per group of the serial scan's group-end judgment, as in PrefixSum's
// serial scan (prefix_sum_chunking.cpp).
constexpr int group_bytes = 16;
static_assert(group_bytes <= gear_common::shifted_table_set::shift_count,
	"the shifted Gear tables must cover every group position");

// A scan position and the fingerprint of the byte before it.
struct scan_state {
	uint64_t pos;
	uint32_t pattern;
};

// Whether group-end judgment can judge every mask of a chunk: it shifts masks
// left by up to group_bytes - 1 within the 32-bit fingerprint, and the hard
// mask is the widest (at most 17 bits).
static bool group_end_fits(const CdczMasks& masks) {
	return masks.hard <= (0xffffffffu >> (group_bytes - 1));
}

// One unrolled group step: adds the shifted Gear entry for byte K and reports
// whether that position is a cut. Expanded over std::index_sequence by
// group_steps (fold expression): forces the unroll on MSVC, which ignores
// #pragma GCC unroll. Kept as an ALWAYS_INLINE function template rather than
// a lambda for unroll_until: the lambda call operator is not reliably
// inlined at every expansion.
template <std::size_t K>
static ALWAYS_INLINE bool group_step(uint32_t& value, const unsigned char* data,
		uint64_t pos, const uint32_t* masks, uint64_t& hit_pos,
		uint32_t& hit_value) {
	value += gear_common::table_32_shifted
		.entries[group_bytes - 1 - K][data[pos + K]];
	// Cuts are rare; the hint keeps the no-cut path in line.
	if (UNLIKELY((value & masks[K]) == 0)) {
		// Exact in the low 17 + K bits, which covers every mask of the chunk.
		hit_pos = pos + K;
		hit_value = value >> (group_bytes - 1 - K);
		return true;
	}
	return false;
}

// Expands the group_bytes steps in order; the || fold short-circuits at the
// first cut, preserving the serial loop's semantics.
template <std::size_t... K>
static ALWAYS_INLINE bool group_steps(std::index_sequence<K...>,
		uint32_t& value, const unsigned char* data, uint64_t pos,
		const uint32_t* masks, uint64_t& hit_pos, uint32_t& hit_value) {
	return (group_step<K>(value, data, pos, masks, hit_pos, hit_value) || ...);
}

// Scans from state.pos to end and returns the state at the first position
// whose fingerprint has no bit of mask set (pattern at its fingerprint), or
// with pos at end (pattern at the fingerprint of end - 1) if there is none.
//
// With group_end, group-end judgment rolls group_bytes bytes per iteration:
// the running value starts at pattern << group_bytes and adds the Gear entry
// of byte k shifted left by group_bytes - 1 - k, so after byte k it is that
// position's fingerprint shifted left by group_bytes - 1 - k, and it is judged
// against mask shifted the same way. This extends FastCDC's rolling two bytes
// each time (Xia et al., TPDS 2020, Section 3.7) to whole groups. The caller
// enables it only when every mask of the chunk fits in 32 bits shifted.
//
// Kept out of line: inlined into the chunk loop, GCC hoists the shifted masks
// of all three scans of a chunk out of it and tests most of them from the
// stack.
static NOINLINE scan_state scan_until(const unsigned char* data,
		scan_state state, uint64_t end, uint32_t mask, bool group_end) {
	uint64_t pos = state.pos;
	uint32_t pattern = state.pattern;
	if (group_end) {
		// Built as a chain of shifts: written as independent shifts, GCC
		// vectorizes them under AVX flags and the loop then moves each mask
		// out of a vector register.
		uint32_t masks[group_bytes];
		masks[group_bytes - 1] = mask;
		for (int k = group_bytes - 2; k >= 0; --k) {
			masks[k] = masks[k + 1] << 1;
		}
		for (; pos + group_bytes <= end; pos += group_bytes) {
			uint32_t value = pattern << group_bytes;
			uint64_t hit_pos = 0;
			uint32_t hit_value = 0;
			if (group_steps(std::make_index_sequence<group_bytes>{}, value, data,
					pos, masks, hit_pos, hit_value)) {
				return {hit_pos, hit_value};
			}
			pattern = value;
		}
	}
	for (; pos < end; pos++) {
		pattern = (pattern << 1) + gear_common::table_32[data[pos]];
		if (!(pattern & mask)) {
			return {pos, pattern};
		}
	}
	return {pos, pattern};
}

// CDCZ's cut for the chunk starting at data[start], with data available up to
// end: the first hard-mask match from start + min to start + avg, else the
// first easy-mask match before start + max. Without one, a chunk that reaches
// max (more than max bytes remain, or data_ends is false) is cut at the first
// backup-mask match after start + avg, else at start + max (SuperCDC's
// fallback); when the data ends within max bytes the chunk ends with it. Each
// fingerprint covers the 32 bytes before its position, as in the SIMD lanes.
// Always inlined so the masks stay in registers instead of being reloaded from
// stack arguments for every byte.
static ALWAYS_INLINE uint64_t cdcz_serial_cut(const unsigned char* data, uint64_t start,
		uint64_t end, const CdczMasks& masks, uint64_t min_block_size,
		uint64_t avg_block_size, uint64_t max_block_size, bool data_ends) {
	if (end - start <= min_block_size) {
		return end;
	}
	const uint32_t hard_mask = masks.hard;
	const uint32_t easy_mask = masks.easy;
	const uint32_t backup_mask = masks.backup;
	const bool group_end = group_end_fits(masks);
	const uint64_t limit = std::min(end, start + max_block_size);
	const uint64_t first_phase = std::min(limit, start + avg_block_size);
	scan_state state{start + min_block_size, 0};
	for (uint64_t i = state.pos >= GEAR_HASHLEN ? state.pos - GEAR_HASHLEN : 0;
			i < state.pos; i++) {
		state.pattern = (state.pattern << 1) + gear_common::table_32[data[i]];
	}
	state = scan_until(data, state, first_phase, hard_mask, group_end);
	if (state.pos < first_phase) {
		return state.pos;
	}
	// Up to the first backup-mask match, then the easy mask only, as in
	// SuperCDC: an easy-mask match is also a backup-mask match.
	state = scan_until(data, state, limit, backup_mask, group_end);
	if (state.pos == limit || !(state.pattern & easy_mask)) {
		return state.pos;
	}
	const uint64_t backup = state.pos;
	++state.pos;
	state = scan_until(data, state, limit, easy_mask, group_end);
	if (state.pos < limit) {
		return state.pos;
	}
	const bool reached_max = !data_ends || end - start > max_block_size;
	return reached_max ? backup : limit;
}

// Serial phase one: the cuts of the SIMD versions, chunk by chunk, with a
// final cut at the end of the data.
static void cdcz_chunking_phase_one_serial(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	const CdczMasks masks = make_level_one_masks(mask, avg_block_size);
	uint64_t prev_cut_offset = 0;
	while (prev_cut_offset < file_size) {
		prev_cut_offset = cdcz_serial_cut(file_data, prev_cut_offset, file_size,
			masks, min_block_size, avg_block_size, max_block_size, true);
		cutpoints.emplace_back(prev_cut_offset);
	}
}

static inline bool is_chunk_invariance_condition_satisfied(
  bool is_prev_candidate_hard, uint64_t dist_with_prev, CutPointCandidateType new_candidate_type,
  uint64_t min_size, uint64_t avg_size, uint64_t max_size
) {
	return is_prev_candidate_hard &&
	  // Given that the previous candidate is of HARD type, either it will be used, or it will be discarded which can only happen
	  // if a cut was used with at most min_size distance before the previous candidate. Knowing the previous cut to be used is
	  // at most at distance_w_prev_cut_candidate + min_size distance we can ensure we don't violate max_size if we use the current candidate.
	  (dist_with_prev + min_size <= max_size) &&
	  (
		// We also need to check that the current candidate is actually eligible, a HARD type cut needs to be at least min_size from the previous
		// cut to be valid, whereas an EASY cut needs to be at least avg_size from it.
		// Note that we check using distance_w_prev_cut_candidate, with the same logic as the check we did for the max_size, if it won't be used
		// then the actual distance to the previous cut will be even larger so these conditions will also validate the eligibility of the current
		// candidate in that case
		(new_candidate_type == CutPointCandidateType::HARD_CUT_MASK && dist_with_prev >= min_size) ||
		(new_candidate_type == CutPointCandidateType::EASY_CUT_MASK && dist_with_prev >= avg_size)
	  );
}

#if defined(__AVX2__) || defined(__AVX512F__)
static uint64_t find_supercdc_backup_cut(
		const unsigned char* RESTRICT file_data, uint64_t prev_cut_pos,
		uint64_t avg_block_size, uint64_t max_block_size, uint32_t backup_mask) {
	const uint64_t search_start = prev_cut_pos + avg_block_size;
	const uint64_t search_end = prev_cut_pos + max_block_size;

	const uint64_t warmup_start = search_start >= GEAR_HASHLEN ? search_start - GEAR_HASHLEN : 0;
	uint32_t pattern = 0;
	for (uint64_t pos = warmup_start; pos < search_start; pos++) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[pos]];
	}
	for (uint64_t pos = search_start; pos < search_end; pos++) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[pos]];
		if (!(pattern & backup_mask)) {
			return pos;
		}
	}
	return search_end;
}
#endif

#if defined(__AVX512F__)
#define doGearAvx512(hash, cbytes) {\
					hash = _mm512_slli_epi32(hash, 1);\
					__m512i idx = _mm512_and_epi32(cbytes, cmask);\
					cbytes = _mm512_srli_epi32(cbytes, 8);\
					__m512i tentry = _mm512_i32gather_epi32(idx, gear_common::table_32, 4);\
					hash = _mm512_add_epi32(hash, tentry);}

// The SIMD kernel helpers and per-hash lambda below are always inlined:
// they run once per vector in every kernel's scan loop.
static ALWAYS_INLINE void load_and_transpose_16x8_epi32_avx512(
	const unsigned char* RESTRICT file_data,
	const uint32_t (&lane_positions)[16],
	const uint32_t (&lane_end_positions)[16],
	__m512i (&columns)[8]);

template<bool SCHEDULE_GATHERS, bool USE_LOAD_TRANSPOSE>
// PRECONDITION: file_size fits in one CDCZ window, so every SIMD lane offset
// fits in a signed 32-bit index.
static void cdcz_chunking_phase_one_avx512_gear_impl(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	static constexpr uint32_t LANE_COUNT = 16;
	std::array<LaneCandidateResults, LANE_COUNT> lane_results{};
	std::array<bool, LANE_COUNT> lane_achieved_chunk_invariance{};
	lane_achieved_chunk_invariance.fill(false);
	lane_achieved_chunk_invariance[0] = true;

	const CdczMasks masks = make_level_one_masks(mask, avg_block_size);
	const uint32_t hard_mask = masks.hard;
	const uint32_t easy_mask = masks.easy;
	const uint32_t backup_mask = masks.backup;
	const __m512i mm_break_mark_hard = _mm512_set1_epi32(hard_mask);
	const __m512i mm_break_mark_easy = _mm512_set1_epi32(easy_mask);
	const __m512i cmask = _mm512_set1_epi32(0xff);
	const __m512i zero_vec = _mm512_setzero_si512();
	const __m512i high_bit_vec = _mm512_set1_epi32(static_cast<int32_t>(1u << 31));
	uint64_t file_data_offset = 0;
	uint64_t total_bytes_left = file_size;
	uint64_t prev_cut_offset = 0;

	const auto consume_lane_results = [&]() {
		for (auto& lane_result : lane_results) {
			lane_result.for_each([&](const CutPointCandidate& candidate) {
				if (candidate.offset <= prev_cut_offset) {
					return;
				}

				while (candidate.offset - prev_cut_offset >= max_block_size) {
					const uint64_t backup_pos = find_supercdc_backup_cut(
						file_data, prev_cut_offset, avg_block_size, max_block_size, backup_mask);
					if (backup_pos < prev_cut_offset + max_block_size) {
						prev_cut_offset = backup_pos;
						cutpoints.emplace_back(prev_cut_offset);
					}
					else if (candidate.offset != prev_cut_offset + max_block_size) {
						prev_cut_offset += max_block_size;
						cutpoints.emplace_back(prev_cut_offset);
					}
					else break;
				}

				const uint64_t dist_with_prev = candidate.offset - prev_cut_offset;
				const bool candidate_is_eligible =
					(candidate.type == CutPointCandidateType::HARD_CUT_MASK && dist_with_prev >= min_block_size) ||
					(candidate.type == CutPointCandidateType::EASY_CUT_MASK && dist_with_prev >= avg_block_size) ||
					candidate.type == CutPointCandidateType::SUPERCDC_BACKUP_MASK ||
					candidate.type == CutPointCandidateType::MAX_SIZE ||
					candidate.type == CutPointCandidateType::EOF_CUT;
				if (candidate_is_eligible) {
					prev_cut_offset = candidate.offset;
					cutpoints.emplace_back(prev_cut_offset);
				}
			});
			lane_result.clear_and_release();
		}
	};

	while (total_bytes_left > std::max<uint64_t>(2ull * LANE_COUNT * GEAR_HASHLEN, min_block_size)) {  // if bytes left are too few just complete the remainder with serial version
		const CdczWindowLayout window_layout =
			make_cdcz_window_layout(total_bytes_left, LANE_COUNT);
		const uint64_t window_bytes = window_layout.window_bytes;
		const uint64_t bytes_per_lane_without_overlap =
			window_layout.bytes_per_lane_without_overlap;
		const uint64_t bytes_per_lane = window_layout.bytes_per_lane;

		const uint64_t expected_candidates_per_lane =
			((bytes_per_lane + avg_block_size - 1) / avg_block_size) + 2;
		for (uint32_t lane_i = 0; lane_i < LANE_COUNT; lane_i++) {
			lane_results[lane_i].reset(
				file_data_offset + lane_i * bytes_per_lane_without_overlap,
				bytes_per_lane, expected_candidates_per_lane);
		}

		__m512i vindex = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
		// bytes_per_lane_without_overlap used for each lane's start pos, lanes overlap at the end of their data into next lane's data.
		// This applies even for the last lane, the next iteration will start at the start of the last lane's overlap data.
		vindex = _mm512_mullo_epi32(vindex, _mm512_set1_epi32(bytes_per_lane_without_overlap));
		const __m512i vindex_end = _mm512_add_epi32(
			vindex,
			_mm512_set1_epi32(static_cast<int32_t>(bytes_per_lane))
		);
		alignas(64) uint32_t lane_end_positions[LANE_COUNT];
		_mm512_store_si512(reinterpret_cast<__m512i*>(lane_end_positions), vindex_end);
		std::array<uint64_t, LANE_COUNT> lane_candidate_floor{};

		__m512i hash = zero_vec;
		__m512i candidates_hard_vmask = zero_vec;
		__m512i candidates_easy_vmask = zero_vec;
		__m512i warmup_cbytes[8]{};
		if constexpr (USE_LOAD_TRANSPOSE) {
			alignas(64) uint32_t lane_positions[LANE_COUNT];
			_mm512_store_si512(reinterpret_cast<__m512i*>(lane_positions), vindex);
			load_and_transpose_16x8_epi32_avx512(
				file_data + file_data_offset,
				lane_positions,
				lane_end_positions,
				warmup_cbytes);
		}
		// First do the "warmup" so each lane gets the valid GEAR hash pattern after the overlap with the previous lane's data
		// ( for the first lane on the first segment we assume the minimum chunk size >= GEAR_HASHLEN )
		for (int warmup_iter = 0; warmup_iter < 8; warmup_iter++) {
			__m512i cbytes = USE_LOAD_TRANSPOSE
				? warmup_cbytes[warmup_iter]
				: _mm512_i32gather_epi32(
					vindex, file_data + file_data_offset + (4 * warmup_iter), 1);
			for (uint64_t j = 0; j < sizeof(int32_t); j++) {
				doGearAvx512(hash, cbytes);
			}
		}
		vindex = _mm512_add_epi32(vindex, _mm512_set1_epi32(32));
		__mmask16 lanes_at_end = _mm512_cmpeq_epi32_mask(vindex, vindex_end);
		while (lanes_at_end != static_cast<__mmask16>(0xffff)) {
			const __mmask16 active_lanes_mask = static_cast<__mmask16>(~lanes_at_end);
			const __m512i candidate_high_bit_vec = _mm512_maskz_mov_epi32(active_lanes_mask, high_bit_vec);
			const auto record_candidate_masks = [&](const __m512i current_hash) ALWAYS_INLINE_LAMBDA {
					const __mmask16 lane_easy_mask = static_cast<__mmask16>(
						_mm512_testn_epi32_mask(current_hash, mm_break_mark_easy) & active_lanes_mask);
					candidates_easy_vmask = _mm512_srli_epi32(candidates_easy_vmask, 1);
					candidates_hard_vmask = _mm512_srli_epi32(candidates_hard_vmask, 1);
					if (lane_easy_mask == 0) {
						return;
					}
					candidates_easy_vmask = _mm512_or_epi32(
						candidates_easy_vmask,
						_mm512_maskz_mov_epi32(lane_easy_mask, candidate_high_bit_vec)
					);
					const __mmask16 lane_hard_mask = static_cast<__mmask16>(
						_mm512_testn_epi32_mask(current_hash, mm_break_mark_hard) & active_lanes_mask);
					candidates_hard_vmask = _mm512_or_epi32(
						candidates_hard_vmask,
						_mm512_maskz_mov_epi32(lane_hard_mask, candidate_high_bit_vec)
					);
			};

			if constexpr (SCHEDULE_GATHERS) {
				__m512i cbytes_by_gather[8];
				__m512i tentries_by_gather[8][4];
				if constexpr (USE_LOAD_TRANSPOSE) {
					alignas(64) uint32_t lane_positions[LANE_COUNT];
					_mm512_store_si512(reinterpret_cast<__m512i*>(lane_positions), vindex);
					load_and_transpose_16x8_epi32_avx512(
						file_data + file_data_offset,
						lane_positions,
						lane_end_positions,
						cbytes_by_gather);
				}
				else {
					for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
						cbytes_by_gather[inner_gather_i] = _mm512_mask_i32gather_epi32(
							zero_vec, active_lanes_mask, vindex,
							file_data + file_data_offset + (4 * inner_gather_i), 1);
					}
				}
				for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
					const __m512i cbytes = cbytes_by_gather[inner_gather_i];
					const __m512i idx0 = _mm512_and_epi32(cbytes, cmask);
					const __m512i idx1 = _mm512_and_epi32(_mm512_srli_epi32(cbytes, 8), cmask);
					const __m512i idx2 = _mm512_and_epi32(_mm512_srli_epi32(cbytes, 16), cmask);

					const __m512i idx3 = _mm512_srli_epi32(cbytes, 24);
					tentries_by_gather[inner_gather_i][0] = _mm512_i32gather_epi32(idx0, gear_common::table_32, 4);
					tentries_by_gather[inner_gather_i][1] = _mm512_i32gather_epi32(idx1, gear_common::table_32, 4);
					tentries_by_gather[inner_gather_i][2] = _mm512_i32gather_epi32(idx2, gear_common::table_32, 4);
					tentries_by_gather[inner_gather_i][3] = _mm512_i32gather_epi32(idx3, gear_common::table_32, 4);
				}
				for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
					for (uint32_t byte_i = 0; byte_i < 4; byte_i++) {
						hash = _mm512_add_epi32(
							_mm512_slli_epi32(hash, 1),
							tentries_by_gather[inner_gather_i][byte_i]);
						record_candidate_masks(hash);
					}
				}
			}
			else {
				for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
					__m512i cbytes = _mm512_mask_i32gather_epi32(
						zero_vec, active_lanes_mask, vindex,
						file_data + file_data_offset + (4 * inner_gather_i), 1);
					for (uint64_t j = 0; j < sizeof(int32_t); j++) {
						doGearAvx512(hash, cbytes);
						record_candidate_masks(hash);
					}
				}
			}

			if (_mm512_cmpneq_epi32_mask(candidates_easy_vmask, zero_vec) == 0) {
				candidates_easy_vmask = zero_vec;
				candidates_hard_vmask = zero_vec;
				vindex = _mm512_min_epi32(
					_mm512_add_epi32(vindex, _mm512_set1_epi32(GEAR_HASHLEN)),
					vindex_end
				);
				lanes_at_end = _mm512_cmpeq_epi32_mask(vindex, vindex_end);
				continue;
			}

			alignas(64) uint32_t hard_bitmap_words[LANE_COUNT];
			alignas(64) uint32_t easy_bitmap_words[LANE_COUNT];
			alignas(64) uint32_t current_lane_positions[LANE_COUNT];
			alignas(64) uint32_t next_lane_positions[LANE_COUNT];
			_mm512_store_si512(reinterpret_cast<__m512i*>(hard_bitmap_words), candidates_hard_vmask);
			_mm512_store_si512(reinterpret_cast<__m512i*>(easy_bitmap_words), candidates_easy_vmask);
			_mm512_store_si512(reinterpret_cast<__m512i*>(current_lane_positions), vindex);
			std::copy(
				std::begin(current_lane_positions),
				std::end(current_lane_positions),
				std::begin(next_lane_positions)
			);

			for (uint32_t lane_i = 0; lane_i < LANE_COUNT; lane_i++) {
				if (current_lane_positions[lane_i] == lane_end_positions[lane_i]) {
					continue;
				}

				const uint64_t current_batch_end =
					static_cast<uint64_t>(current_lane_positions[lane_i]) + GEAR_HASHLEN;
				const uint64_t normal_next_pos = std::min<uint64_t>(
					current_batch_end,
					lane_end_positions[lane_i]
				);
				uint64_t desired_next_pos = normal_next_pos;
				bool lane_accepted_candidate = false;

				uint32_t candidates_easy_bits = easy_bitmap_words[lane_i];
				while (candidates_easy_bits != 0) {
					const uint32_t bit = trailing_zeros_u32(candidates_easy_bits);
					candidates_easy_bits &= candidates_easy_bits - 1;
					const uint64_t candidate_relative_pos =
						static_cast<uint64_t>(current_lane_positions[lane_i]) + bit;
					if (candidate_relative_pos < lane_candidate_floor[lane_i]) {
						continue;
					}

					const uint64_t candidate_pos = file_data_offset + candidate_relative_pos;
					const auto result_type = ((hard_bitmap_words[lane_i] >> bit) & 1u) != 0
						? CutPointCandidateType::HARD_CUT_MASK
						: CutPointCandidateType::EASY_CUT_MASK;
					if (!lane_achieved_chunk_invariance[lane_i]) {
						if (!lane_results[lane_i].empty()) {
							const auto& prev_cut_candidate = lane_results[lane_i].back();
							const uint64_t dist_with_prev = candidate_pos - prev_cut_candidate.offset;
							const bool is_prev_candidate_hard = prev_cut_candidate.type == CutPointCandidateType::HARD_CUT_MASK;
							if (is_chunk_invariance_condition_satisfied(
								is_prev_candidate_hard, dist_with_prev, result_type,
								min_block_size, avg_block_size, max_block_size)) {
								lane_achieved_chunk_invariance[lane_i] = true;
							}
						}
						lane_results[lane_i].push_back({result_type, candidate_pos});
					}
					else {
						uint64_t prev_cut_pos = lane_results[lane_i].empty()
							? prev_cut_offset : lane_results[lane_i].back().offset;
						uint64_t dist_with_prev = candidate_pos - prev_cut_pos;

						while (dist_with_prev >= max_block_size) {
							const uint64_t backup_pos = find_supercdc_backup_cut(
								file_data, prev_cut_pos, avg_block_size, max_block_size, backup_mask);
							if (backup_pos < prev_cut_pos + max_block_size) {
								prev_cut_pos = backup_pos;
								lane_results[lane_i].push_back({CutPointCandidateType::SUPERCDC_BACKUP_MASK, prev_cut_pos});
							}
							else {
								prev_cut_pos += max_block_size;
								lane_results[lane_i].push_back({CutPointCandidateType::MAX_SIZE, prev_cut_pos});
							}
							dist_with_prev = candidate_pos - prev_cut_pos;
						}

						if ((result_type == CutPointCandidateType::HARD_CUT_MASK && dist_with_prev >= min_block_size) ||
							(result_type == CutPointCandidateType::EASY_CUT_MASK && dist_with_prev >= avg_block_size)) {
							lane_results[lane_i].push_back({result_type, candidate_pos});
							lane_candidate_floor[lane_i] = candidate_relative_pos + min_block_size;
							uint64_t washout_start = lane_candidate_floor[lane_i] >= GEAR_HASHLEN
								? lane_candidate_floor[lane_i] - GEAR_HASHLEN : 0;
							washout_start &= ~(static_cast<uint64_t>(GEAR_HASHLEN) - 1);
							desired_next_pos = std::max<uint64_t>(normal_next_pos, washout_start);
							lane_accepted_candidate = true;
						}
					}
				}

				uint64_t next_lane_pos = normal_next_pos;
				if (lane_accepted_candidate) {
					next_lane_pos = std::min<uint64_t>(desired_next_pos, lane_end_positions[lane_i]);
				}
				next_lane_positions[lane_i] = static_cast<uint32_t>(next_lane_pos);
			}

			vindex = _mm512_load_si512(reinterpret_cast<const __m512i*>(next_lane_positions));
			candidates_easy_vmask = zero_vec;
			candidates_hard_vmask = zero_vec;
			lanes_at_end = _mm512_cmpeq_epi32_mask(vindex, vindex_end);
		}

		consume_lane_results();
		lane_achieved_chunk_invariance.fill(false);
		lane_achieved_chunk_invariance[0] = true;

		file_data_offset += window_bytes - GEAR_HASHLEN;
		total_bytes_left -= window_bytes - GEAR_HASHLEN;
	}

	// Deal with any leftover data serially
	file_data_offset = file_data_offset >= GEAR_HASHLEN ? file_data_offset - GEAR_HASHLEN : 0;
	uint32_t pattern = 0;
	// "Regenerate" the gear hash so we can continue with leftover data as if we didn't separate the processing
	for (int j = 0; j < GEAR_HASHLEN && file_data_offset < file_size; j++) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[file_data_offset]];
		file_data_offset++;
	}
	lane_results[LANE_COUNT - 1].reset(file_data_offset,
		file_size - file_data_offset,
		((file_size - file_data_offset + avg_block_size - 1) /
			avg_block_size) + 2);
	// Finish the remaining data and add results to the cutpoint list.
	while (file_data_offset < file_size) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[file_data_offset]];
		if (!(pattern & easy_mask)) {
			const auto result_type = !(pattern & hard_mask)
				? CutPointCandidateType::HARD_CUT_MASK
				: CutPointCandidateType::EASY_CUT_MASK;
			lane_results[LANE_COUNT - 1].push_back({result_type, file_data_offset});
		}
		file_data_offset++;
	}

	consume_lane_results();

	while (file_size - prev_cut_offset > max_block_size) {
		const uint64_t backup_pos = find_supercdc_backup_cut(
			file_data, prev_cut_offset, avg_block_size, max_block_size, backup_mask);
		prev_cut_offset = backup_pos < prev_cut_offset + max_block_size
			? backup_pos : prev_cut_offset + max_block_size;
		cutpoints.emplace_back(prev_cut_offset);
	}
	// Add a final cut for the end of the file
	if (prev_cut_offset < file_size) {
		cutpoints.emplace_back(file_size);
	}
}

static void cdcz_chunking_phase_one_avx512_gear(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	cdcz_chunking_phase_one_avx512_gear_impl<false, false>(
		mask, avg_block_size, min_block_size, max_block_size,
		file_data, file_size, cutpoints);
}
#undef doGearAvx512

static inline void gather_gear_entries_avx512(
		__m512i cbytes,
		__m512i byte_mask,
		__m512i& tentry0,

		__m512i& tentry1,
		__m512i& tentry2,
		__m512i& tentry3) {
	const __m512i idx0 = _mm512_and_epi32(cbytes, byte_mask);
	const __m512i idx1 = _mm512_and_epi32(_mm512_srli_epi32(cbytes, 8), byte_mask);
	const __m512i idx2 = _mm512_and_epi32(_mm512_srli_epi32(cbytes, 16), byte_mask);
	const __m512i idx3 = _mm512_srli_epi32(cbytes, 24);

	tentry0 = _mm512_i32gather_epi32(idx0, gear_common::table_32, 4);
	tentry1 = _mm512_i32gather_epi32(idx1, gear_common::table_32, 4);
	tentry2 = _mm512_i32gather_epi32(idx2, gear_common::table_32, 4);
	tentry3 = _mm512_i32gather_epi32(idx3, gear_common::table_32, 4);
}

static inline void roll_gear_avx512(__m512i& hash, __m512i tentry) {
	hash = _mm512_add_epi32(_mm512_slli_epi32(hash, 1), tentry);
}

static void cdcz_chunking_phase_one_avx512_gear_with_gather_scheduling(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	cdcz_chunking_phase_one_avx512_gear_impl<true, false>(
		mask, avg_block_size, min_block_size, max_block_size,
		file_data, file_size, cutpoints);
}
#endif

#if defined(__AVX2__)
#define doGearAvx2(hash, cbytes) {\
					hash = _mm256_slli_epi32(hash, 1);\
					__m256i idx = _mm256_and_si256(cbytes, cmask);\
					cbytes = _mm256_srli_epi32(cbytes, 8);\
					__m256i tentry = _mm256_i32gather_epi32(reinterpret_cast<const int*>(gear_common::table_32), idx, 4);\
					hash = _mm256_add_epi32(hash, tentry);}

static ALWAYS_INLINE void gather_gear_entries_avx2(
		__m256i cbytes,
		__m256i byte_mask,
		__m256i& tentry0,
		__m256i& tentry1,
		__m256i& tentry2,
		__m256i& tentry3) {
	const __m256i idx0 = _mm256_and_si256(cbytes, byte_mask);
	const __m256i idx1 = _mm256_and_si256(_mm256_srli_epi32(cbytes, 8), byte_mask);
	const __m256i idx2 = _mm256_and_si256(_mm256_srli_epi32(cbytes, 16), byte_mask);
	const __m256i idx3 = _mm256_srli_epi32(cbytes, 24);

	tentry0 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(gear_common::table_32), idx0, 4);
	tentry1 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(gear_common::table_32), idx1, 4);
	tentry2 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(gear_common::table_32), idx2, 4);
	tentry3 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(gear_common::table_32), idx3, 4);
}

static ALWAYS_INLINE void roll_gear_avx2(__m256i& hash, __m256i tentry) {
	hash = _mm256_add_epi32(_mm256_slli_epi32(hash, 1), tentry);
}

static ALWAYS_INLINE void load_and_transpose_8x8_epi32_avx2(
		const unsigned char* RESTRICT file_data,
		const uint32_t (&lane_positions)[8],
		const uint32_t (&lane_end_positions)[8],
		__m256i (&columns)[8]) {
	assert((reinterpret_cast<std::uintptr_t>(file_data) % GEAR_HASHLEN) == 0);
	__m256i rows[8];
	for (uint32_t lane_i = 0; lane_i < 8; lane_i++) {
		assert((lane_positions[lane_i] % GEAR_HASHLEN) == 0);
		assert((lane_end_positions[lane_i] % GEAR_HASHLEN) == 0);
		rows[lane_i] = lane_positions[lane_i] == lane_end_positions[lane_i]
			? _mm256_setzero_si256()
			: _mm256_load_si256(reinterpret_cast<const __m256i*>(file_data + lane_positions[lane_i]));
	}

	const __m256i unpacked32_0 = _mm256_unpacklo_epi32(rows[0], rows[1]);
	const __m256i unpacked32_1 = _mm256_unpackhi_epi32(rows[0], rows[1]);
	const __m256i unpacked32_2 = _mm256_unpacklo_epi32(rows[2], rows[3]);
	const __m256i unpacked32_3 = _mm256_unpackhi_epi32(rows[2], rows[3]);
	const __m256i unpacked32_4 = _mm256_unpacklo_epi32(rows[4], rows[5]);
	const __m256i unpacked32_5 = _mm256_unpackhi_epi32(rows[4], rows[5]);
	const __m256i unpacked32_6 = _mm256_unpacklo_epi32(rows[6], rows[7]);
	const __m256i unpacked32_7 = _mm256_unpackhi_epi32(rows[6], rows[7]);

	const __m256i unpacked64_0 = _mm256_unpacklo_epi64(unpacked32_0, unpacked32_2);
	const __m256i unpacked64_1 = _mm256_unpackhi_epi64(unpacked32_0, unpacked32_2);
	const __m256i unpacked64_2 = _mm256_unpacklo_epi64(unpacked32_1, unpacked32_3);
	const __m256i unpacked64_3 = _mm256_unpackhi_epi64(unpacked32_1, unpacked32_3);
	const __m256i unpacked64_4 = _mm256_unpacklo_epi64(unpacked32_4, unpacked32_6);
	const __m256i unpacked64_5 = _mm256_unpackhi_epi64(unpacked32_4, unpacked32_6);
	const __m256i unpacked64_6 = _mm256_unpacklo_epi64(unpacked32_5, unpacked32_7);
	const __m256i unpacked64_7 = _mm256_unpackhi_epi64(unpacked32_5, unpacked32_7);

	columns[0] = _mm256_permute2x128_si256(unpacked64_0, unpacked64_4, 0x20);
	columns[1] = _mm256_permute2x128_si256(unpacked64_1, unpacked64_5, 0x20);
	columns[2] = _mm256_permute2x128_si256(unpacked64_2, unpacked64_6, 0x20);
	columns[3] = _mm256_permute2x128_si256(unpacked64_3, unpacked64_7, 0x20);
	columns[4] = _mm256_permute2x128_si256(unpacked64_0, unpacked64_4, 0x31);
	columns[5] = _mm256_permute2x128_si256(unpacked64_1, unpacked64_5, 0x31);
	columns[6] = _mm256_permute2x128_si256(unpacked64_2, unpacked64_6, 0x31);
	columns[7] = _mm256_permute2x128_si256(unpacked64_3, unpacked64_7, 0x31);
}

// AVX2 version of CDCZ phase one. Sparse lane results are stored individually.
// PRECONDITION: file_size fits in one CDCZ window, so every SIMD lane offset
// fits in a signed 32-bit index.
static void cdcz_chunking_phase_one_avx2_gear(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	static constexpr uint32_t LANE_COUNT = 8;
	std::array<LaneCandidateResults, LANE_COUNT> lane_results{};
	std::array<bool, LANE_COUNT> lane_achieved_chunk_invariance{};
	lane_achieved_chunk_invariance.fill(false);
	lane_achieved_chunk_invariance[0] = true;

	const CdczMasks masks = make_level_one_masks(mask, avg_block_size);
	const uint32_t hard_mask = masks.hard;
	const uint32_t easy_mask = masks.easy;
	const uint32_t backup_mask = masks.backup;
	const __m256i mm_break_mark_hard = _mm256_set1_epi32(hard_mask);
	const __m256i mm_break_mark_easy = _mm256_set1_epi32(easy_mask);
	const __m256i cmask = _mm256_set1_epi32(0xff);
	const __m256i zero_vec = _mm256_setzero_si256();
	const __m256i high_bit_vec = _mm256_set1_epi32(static_cast<int32_t>(1u << 31));
	uint64_t file_data_offset = 0;
	uint64_t total_bytes_left = file_size;
	uint64_t prev_cut_offset = 0;

	const auto consume_lane_results = [&]() {
		for (auto& lane_result : lane_results) {
			lane_result.for_each([&](const CutPointCandidate& candidate) {
				if (candidate.offset <= prev_cut_offset) {
					return;
				}

				while (candidate.offset - prev_cut_offset >= max_block_size) {
					const uint64_t backup_pos = find_supercdc_backup_cut(
						file_data, prev_cut_offset, avg_block_size, max_block_size, backup_mask);
					if (backup_pos < prev_cut_offset + max_block_size) {
						prev_cut_offset = backup_pos;
						cutpoints.emplace_back(prev_cut_offset);
					}
					else if (candidate.offset != prev_cut_offset + max_block_size) {
						prev_cut_offset += max_block_size;
						cutpoints.emplace_back(prev_cut_offset);
					}
					else break;
				}

				const uint64_t dist_with_prev = candidate.offset - prev_cut_offset;
				const bool candidate_is_eligible =
					(candidate.type == CutPointCandidateType::HARD_CUT_MASK && dist_with_prev >= min_block_size) ||
					(candidate.type == CutPointCandidateType::EASY_CUT_MASK && dist_with_prev >= avg_block_size) ||
					candidate.type == CutPointCandidateType::SUPERCDC_BACKUP_MASK ||
					candidate.type == CutPointCandidateType::MAX_SIZE ||
					candidate.type == CutPointCandidateType::EOF_CUT;
				if (candidate_is_eligible) {
					prev_cut_offset = candidate.offset;
					cutpoints.emplace_back(prev_cut_offset);
				}

			});
			lane_result.clear_and_release();
		}
	};

	while (total_bytes_left > std::max<uint64_t>(2ull * LANE_COUNT * GEAR_HASHLEN, min_block_size)) {
		const CdczWindowLayout window_layout =
			make_cdcz_window_layout(total_bytes_left, LANE_COUNT);
		const uint64_t window_bytes = window_layout.window_bytes;
		const uint64_t bytes_per_lane_without_overlap =
			window_layout.bytes_per_lane_without_overlap;
		const uint64_t bytes_per_lane = window_layout.bytes_per_lane;

		const uint64_t expected_candidates_per_lane =
			((bytes_per_lane + avg_block_size - 1) / avg_block_size) + 2;
		for (uint32_t lane_i = 0; lane_i < LANE_COUNT; lane_i++) {
			lane_results[lane_i].reset(
				file_data_offset + lane_i * bytes_per_lane_without_overlap,
				bytes_per_lane, expected_candidates_per_lane);
		}

		__m256i vindex = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
		vindex = _mm256_mullo_epi32(vindex, _mm256_set1_epi32(bytes_per_lane_without_overlap));
		const __m256i vindex_end = _mm256_add_epi32(
			vindex,
			_mm256_set1_epi32(static_cast<int32_t>(bytes_per_lane))
		);
		alignas(32) uint32_t lane_end_positions[LANE_COUNT];
		_mm256_store_si256(reinterpret_cast<__m256i*>(lane_end_positions), vindex_end);
		const __m256i all_lanes_mask = _mm256_set1_epi32(-1);
		std::array<uint64_t, LANE_COUNT> lane_candidate_floor{};

		__m256i hash = zero_vec;
		__m256i candidates_hard_vmask = zero_vec;
		__m256i candidates_easy_vmask = zero_vec;
		for (int warmup_iter = 0; warmup_iter < 8; warmup_iter++) {
			__m256i cbytes = _mm256_i32gather_epi32(
				reinterpret_cast<const int*>(file_data + file_data_offset + (4 * warmup_iter)),
				vindex,
				1
			);
			for (uint64_t j = 0; j < sizeof(int32_t); j++) {
				doGearAvx2(hash, cbytes);
			}
		}

		vindex = _mm256_add_epi32(vindex, _mm256_set1_epi32(GEAR_HASHLEN));
		__m256i lanes_at_end = _mm256_cmpeq_epi32(vindex, vindex_end);
		while (_mm256_movemask_epi8(lanes_at_end) != -1) {
			const __m256i active_lanes_mask = _mm256_xor_si256(lanes_at_end, all_lanes_mask);
			const __m256i candidate_high_bit_vec = _mm256_andnot_si256(lanes_at_end, high_bit_vec);
			for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
				__m256i cbytes = _mm256_mask_i32gather_epi32(
					zero_vec,
					reinterpret_cast<const int*>(file_data + file_data_offset + (4 * inner_gather_i)),
					vindex,
					active_lanes_mask,
					1
				);

				for (uint64_t j = 0; j < sizeof(int32_t); j++) {
					doGearAvx2(hash, cbytes);
					const __m256i lane_easy_mask = _mm256_cmpeq_epi32(
						_mm256_and_si256(hash, mm_break_mark_easy),
						zero_vec
					);
					candidates_easy_vmask = _mm256_srli_epi32(candidates_easy_vmask, 1);
					candidates_hard_vmask = _mm256_srli_epi32(candidates_hard_vmask, 1);
					if (_mm256_testz_si256(lane_easy_mask, lane_easy_mask)) {
						continue;
					}
					candidates_easy_vmask = _mm256_or_si256(
						candidates_easy_vmask,
						_mm256_and_si256(lane_easy_mask, candidate_high_bit_vec)
					);
					const __m256i lane_hard_mask = _mm256_cmpeq_epi32(
						_mm256_and_si256(hash, mm_break_mark_hard),
						zero_vec
					);
					candidates_hard_vmask = _mm256_or_si256(
						candidates_hard_vmask,
						_mm256_and_si256(lane_hard_mask, candidate_high_bit_vec)
					);
				}
			}

			if (_mm256_testz_si256(candidates_easy_vmask, candidates_easy_vmask)) {
				candidates_easy_vmask = zero_vec;
				candidates_hard_vmask = zero_vec;
				vindex = _mm256_min_epi32(
					_mm256_add_epi32(vindex, _mm256_set1_epi32(GEAR_HASHLEN)),
					vindex_end
				);
				lanes_at_end = _mm256_cmpeq_epi32(vindex, vindex_end);
				continue;
			}

			alignas(32) uint32_t hard_bitmap_words[LANE_COUNT];
			alignas(32) uint32_t easy_bitmap_words[LANE_COUNT];
			_mm256_store_si256(reinterpret_cast<__m256i*>(hard_bitmap_words), candidates_hard_vmask);
			_mm256_store_si256(reinterpret_cast<__m256i*>(easy_bitmap_words), candidates_easy_vmask);

			alignas(32) uint32_t current_lane_positions[LANE_COUNT];
			alignas(32) uint32_t next_lane_positions[LANE_COUNT];
			_mm256_store_si256(reinterpret_cast<__m256i*>(current_lane_positions), vindex);
			std::copy(
				std::begin(current_lane_positions),
				std::end(current_lane_positions),
				std::begin(next_lane_positions)
			);

			for (uint32_t lane_i = 0; lane_i < LANE_COUNT; lane_i++) {
				if (current_lane_positions[lane_i] == lane_end_positions[lane_i]) {
					continue;
				}

				const uint64_t current_batch_end =
					static_cast<uint64_t>(current_lane_positions[lane_i]) + GEAR_HASHLEN;
				const uint64_t normal_next_pos = std::min<uint64_t>(
					current_batch_end,
					lane_end_positions[lane_i]
				);
				uint64_t desired_next_pos = normal_next_pos;
				bool lane_accepted_candidate = false;

				{
					uint32_t candidates_easy_bits = easy_bitmap_words[lane_i];
					while (candidates_easy_bits != 0) {
						const uint32_t bit = trailing_zeros_u32(candidates_easy_bits);
						candidates_easy_bits &= candidates_easy_bits - 1;
						const uint64_t candidate_relative_pos =
							static_cast<uint64_t>(current_lane_positions[lane_i]) + bit;
						if (candidate_relative_pos < lane_candidate_floor[lane_i]) {
							continue;
						}

						const uint64_t candidate_pos = file_data_offset + candidate_relative_pos;
					const auto result_type = ((hard_bitmap_words[lane_i] >> bit) & 1u) != 0
							? CutPointCandidateType::HARD_CUT_MASK
							: CutPointCandidateType::EASY_CUT_MASK;
						if (!lane_achieved_chunk_invariance[lane_i]) {
							if (!lane_results[lane_i].empty()) {
								const auto& prev_cut_candidate = lane_results[lane_i].back();
								const uint64_t dist_with_prev = candidate_pos - prev_cut_candidate.offset;
								const bool is_prev_candidate_hard = prev_cut_candidate.type == CutPointCandidateType::HARD_CUT_MASK;
										if (is_chunk_invariance_condition_satisfied(is_prev_candidate_hard, dist_with_prev, result_type, min_block_size, avg_block_size, max_block_size)) {
									lane_achieved_chunk_invariance[lane_i] = true;
								}
							}
							lane_results[lane_i].push_back({
								result_type,
								candidate_pos
							});
						}
						else {
							uint64_t prev_cut_pos = lane_results[lane_i].empty() ? prev_cut_offset : lane_results[lane_i].back().offset;
							uint64_t dist_with_prev = candidate_pos - prev_cut_pos;

							while (dist_with_prev >= max_block_size) {
								const uint64_t backup_pos = find_supercdc_backup_cut(
									file_data, prev_cut_pos, avg_block_size, max_block_size, backup_mask);
								if (backup_pos < prev_cut_pos + max_block_size) {
									prev_cut_pos = backup_pos;
									lane_results[lane_i].push_back({CutPointCandidateType::SUPERCDC_BACKUP_MASK, prev_cut_pos});
								}
								else {
									prev_cut_pos += max_block_size;
									lane_results[lane_i].push_back({CutPointCandidateType::MAX_SIZE, prev_cut_pos});
								}
								dist_with_prev = candidate_pos - prev_cut_pos;
							}

							if ((result_type == CutPointCandidateType::HARD_CUT_MASK && dist_with_prev >= min_block_size) ||
							(result_type == CutPointCandidateType::EASY_CUT_MASK && dist_with_prev >= avg_block_size)) {
								lane_results[lane_i].push_back({
									result_type,
									candidate_pos
								});
								lane_candidate_floor[lane_i] = candidate_relative_pos + min_block_size;
								uint64_t washout_start =
									lane_candidate_floor[lane_i] >= GEAR_HASHLEN
										? lane_candidate_floor[lane_i] - GEAR_HASHLEN
										: 0;
								// Jump to the previous aligned position for better CPU load performance.
								washout_start &= ~(static_cast<uint64_t>(GEAR_HASHLEN) - 1);
								desired_next_pos = std::max<uint64_t>(
									normal_next_pos,
									washout_start
								);
								lane_accepted_candidate = true;
							}
						}
					}
				}

				uint64_t next_lane_pos = normal_next_pos;
				if (lane_accepted_candidate) {
					next_lane_pos = std::min<uint64_t>(desired_next_pos, lane_end_positions[lane_i]);
				}

				next_lane_positions[lane_i] = static_cast<uint32_t>(next_lane_pos);
			}


			vindex = _mm256_load_si256(reinterpret_cast<const __m256i*>(next_lane_positions));

			candidates_easy_vmask = zero_vec;
			candidates_hard_vmask = zero_vec;
			lanes_at_end = _mm256_cmpeq_epi32(vindex, vindex_end);
		}

		consume_lane_results();
		lane_achieved_chunk_invariance.fill(false);
		lane_achieved_chunk_invariance[0] = true;

		file_data_offset += window_bytes - GEAR_HASHLEN;
		total_bytes_left -= window_bytes - GEAR_HASHLEN;
	}

	file_data_offset = file_data_offset >= GEAR_HASHLEN ? file_data_offset - GEAR_HASHLEN : 0;
	uint32_t pattern = 0;
	for (int j = 0; j < GEAR_HASHLEN && file_data_offset < file_size; j++) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[file_data_offset]];
		file_data_offset++;
	}
	lane_results[LANE_COUNT - 1].reset(file_data_offset,
		file_size - file_data_offset,
		((file_size - file_data_offset + avg_block_size - 1) /
			avg_block_size) + 2);
	while (file_data_offset < file_size) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[file_data_offset]];
		if (!(pattern & easy_mask)) {
			const auto result_type = !(pattern & hard_mask)
				? CutPointCandidateType::HARD_CUT_MASK
				: CutPointCandidateType::EASY_CUT_MASK;
			lane_results[LANE_COUNT - 1].push_back({result_type, file_data_offset});
		}
		file_data_offset++;
	}

	consume_lane_results();

	// Add as many max size chunks as needed after the last detected cutpoint
	while (file_size - prev_cut_offset > max_block_size) {
		const uint64_t backup_pos = find_supercdc_backup_cut(
			file_data, prev_cut_offset, avg_block_size, max_block_size, backup_mask);
		prev_cut_offset = backup_pos < prev_cut_offset + max_block_size
			? backup_pos : prev_cut_offset + max_block_size;
		cutpoints.emplace_back(prev_cut_offset);
	}
	// Add a final cut for the end of the file
	if (prev_cut_offset < file_size) {
		cutpoints.emplace_back(file_size);
	}
}

// Shared AVX2 CDCZ phase one for scheduled gathers and contiguous lane loads with transpose.
// Sparse lane results are stored individually.
template<bool USE_LOAD_TRANSPOSE>
// PRECONDITION: file_size fits in one CDCZ window, so every SIMD lane offset
// fits in a signed 32-bit index.
static void cdcz_chunking_phase_one_avx2_gear_scheduled_impl(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	static constexpr uint32_t LANE_COUNT = 8;
	std::array<LaneCandidateResults, LANE_COUNT> lane_results{};
	std::array<bool, LANE_COUNT> lane_achieved_chunk_invariance{};
	lane_achieved_chunk_invariance.fill(false);
	lane_achieved_chunk_invariance[0] = true;

	const CdczMasks masks = make_level_one_masks(mask, avg_block_size);
	const uint32_t hard_mask = masks.hard;
	const uint32_t easy_mask = masks.easy;
	const uint32_t backup_mask = masks.backup;
	const __m256i mm_break_mark_hard = _mm256_set1_epi32(hard_mask);
	const __m256i mm_break_mark_easy = _mm256_set1_epi32(easy_mask);
	const __m256i cmask = _mm256_set1_epi32(0xff);
	const __m256i zero_vec = _mm256_setzero_si256();
	const __m256i high_bit_vec = _mm256_set1_epi32(static_cast<int32_t>(1u << 31));
	uint64_t file_data_offset = 0;
	uint64_t total_bytes_left = file_size;
	uint64_t prev_cut_offset = 0;

	const auto consume_lane_results = [&]() {
		for (auto& lane_result : lane_results) {
			lane_result.for_each([&](const CutPointCandidate& candidate) {
				if (candidate.offset <= prev_cut_offset) {
					return;
				}

				while (candidate.offset - prev_cut_offset >= max_block_size) {
					const uint64_t backup_pos = find_supercdc_backup_cut(
						file_data, prev_cut_offset, avg_block_size, max_block_size, backup_mask);
					if (backup_pos < prev_cut_offset + max_block_size) {
						prev_cut_offset = backup_pos;
						cutpoints.emplace_back(prev_cut_offset);
					}
					else if (candidate.offset != prev_cut_offset + max_block_size) {
						prev_cut_offset += max_block_size;
						cutpoints.emplace_back(prev_cut_offset);
					}
					else break;
				}

				const uint64_t dist_with_prev = candidate.offset - prev_cut_offset;
				const bool candidate_is_eligible =
					(candidate.type == CutPointCandidateType::HARD_CUT_MASK && dist_with_prev >= min_block_size) ||
					(candidate.type == CutPointCandidateType::EASY_CUT_MASK && dist_with_prev >= avg_block_size) ||
					candidate.type == CutPointCandidateType::SUPERCDC_BACKUP_MASK ||
					candidate.type == CutPointCandidateType::MAX_SIZE ||
					candidate.type == CutPointCandidateType::EOF_CUT;
				if (candidate_is_eligible) {
					prev_cut_offset = candidate.offset;
					cutpoints.emplace_back(prev_cut_offset);
				}
			});
			lane_result.clear_and_release();
		}
	};

	while (total_bytes_left > std::max<uint64_t>(2ull * LANE_COUNT * GEAR_HASHLEN, min_block_size)) {
		const CdczWindowLayout window_layout =
			make_cdcz_window_layout(total_bytes_left, LANE_COUNT);
		const uint64_t window_bytes = window_layout.window_bytes;
		const uint64_t bytes_per_lane_without_overlap =
			window_layout.bytes_per_lane_without_overlap;
		const uint64_t bytes_per_lane = window_layout.bytes_per_lane;

		const uint64_t expected_candidates_per_lane =
			((bytes_per_lane + avg_block_size - 1) / avg_block_size) + 2;
		for (uint32_t lane_i = 0; lane_i < LANE_COUNT; lane_i++) {
			lane_results[lane_i].reset(
				file_data_offset + lane_i * bytes_per_lane_without_overlap,
				bytes_per_lane, expected_candidates_per_lane);
		}

		__m256i vindex = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
		vindex = _mm256_mullo_epi32(vindex, _mm256_set1_epi32(bytes_per_lane_without_overlap));
		const __m256i vindex_end = _mm256_add_epi32(
			vindex,
			_mm256_set1_epi32(static_cast<int32_t>(bytes_per_lane))
		);
		alignas(32) uint32_t lane_end_positions[LANE_COUNT];
		_mm256_store_si256(reinterpret_cast<__m256i*>(lane_end_positions), vindex_end);
		const __m256i all_lanes_mask = _mm256_set1_epi32(-1);
		std::array<uint64_t, LANE_COUNT> lane_candidate_floor{};

		__m256i hash = zero_vec;
		__m256i candidates_hard_vmask = zero_vec;
		__m256i candidates_easy_vmask = zero_vec;
		__m256i warmup_cbytes[8]{};
		if constexpr (USE_LOAD_TRANSPOSE) {
			alignas(32) uint32_t lane_positions[LANE_COUNT];
			_mm256_store_si256(reinterpret_cast<__m256i*>(lane_positions), vindex);
			load_and_transpose_8x8_epi32_avx2(
				file_data + file_data_offset,
				lane_positions,
				lane_end_positions,
				warmup_cbytes
			);
		}
		for (int warmup_iter = 0; warmup_iter < 8; warmup_iter++) {
			const __m256i cbytes = USE_LOAD_TRANSPOSE
				? warmup_cbytes[warmup_iter]
				: _mm256_i32gather_epi32(
					reinterpret_cast<const int*>(file_data + file_data_offset + (4 * warmup_iter)),
					vindex,
					1
				);
			__m256i tentry0;
			__m256i tentry1;
			__m256i tentry2;
			__m256i tentry3;
			gather_gear_entries_avx2(cbytes, cmask, tentry0, tentry1, tentry2, tentry3);
			roll_gear_avx2(hash, tentry0);
			roll_gear_avx2(hash, tentry1);
			roll_gear_avx2(hash, tentry2);
			roll_gear_avx2(hash, tentry3);
		}

		vindex = _mm256_add_epi32(vindex, _mm256_set1_epi32(GEAR_HASHLEN));
		__m256i cbytes_by_gather[8]{};
		__m256i tentries_by_gather[8][4]{};
		__m256i hashes_by_gather[8][4]{};
		__m256i lanes_at_end = _mm256_cmpeq_epi32(vindex, vindex_end);
		while (_mm256_movemask_epi8(lanes_at_end) != -1) {
			const __m256i candidate_high_bit_vec = _mm256_andnot_si256(lanes_at_end, high_bit_vec);
			if constexpr (USE_LOAD_TRANSPOSE) {
				alignas(32) uint32_t lane_positions[LANE_COUNT];
				_mm256_store_si256(reinterpret_cast<__m256i*>(lane_positions), vindex);
				load_and_transpose_8x8_epi32_avx2(
					file_data + file_data_offset,
					lane_positions,
					lane_end_positions,
					cbytes_by_gather
				);
			}
			else {
				const __m256i active_lanes_mask = _mm256_xor_si256(lanes_at_end, all_lanes_mask);
				for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
					cbytes_by_gather[inner_gather_i] = _mm256_mask_i32gather_epi32(
						zero_vec,
						reinterpret_cast<const int*>(file_data + file_data_offset + (4 * inner_gather_i)),
						vindex,
						active_lanes_mask,

						1
					);
				}
			}

			for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
				auto& tentry = tentries_by_gather[inner_gather_i];
				gather_gear_entries_avx2(cbytes_by_gather[inner_gather_i], cmask, tentry[0], tentry[1], tentry[2], tentry[3]);
			}

			for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
				roll_gear_avx2(hash, tentries_by_gather[inner_gather_i][0]);
				hashes_by_gather[inner_gather_i][0] = hash;
				roll_gear_avx2(hash, tentries_by_gather[inner_gather_i][1]);
				hashes_by_gather[inner_gather_i][1] = hash;
				roll_gear_avx2(hash, tentries_by_gather[inner_gather_i][2]);
				hashes_by_gather[inner_gather_i][2] = hash;
				roll_gear_avx2(hash, tentries_by_gather[inner_gather_i][3]);
				hashes_by_gather[inner_gather_i][3] = hash;
			}

			for (int inner_gather_i = 0; inner_gather_i < 8; inner_gather_i++) {
				for (uint32_t j = 0; j < 4; j++) {
					const __m256i lane_easy_mask = _mm256_cmpeq_epi32(
						_mm256_and_si256(hashes_by_gather[inner_gather_i][j], mm_break_mark_easy),
						zero_vec
					);
					candidates_easy_vmask = _mm256_srli_epi32(candidates_easy_vmask, 1);
					candidates_hard_vmask = _mm256_srli_epi32(candidates_hard_vmask, 1);
					if (_mm256_testz_si256(lane_easy_mask, lane_easy_mask)) {
						continue;
					}
					candidates_easy_vmask = _mm256_or_si256(
						candidates_easy_vmask,
						_mm256_and_si256(lane_easy_mask, candidate_high_bit_vec)
					);
					const __m256i lane_hard_mask = _mm256_cmpeq_epi32(
						_mm256_and_si256(hashes_by_gather[inner_gather_i][j], mm_break_mark_hard),
						zero_vec
					);
					candidates_hard_vmask = _mm256_or_si256(
						candidates_hard_vmask,
						_mm256_and_si256(lane_hard_mask, candidate_high_bit_vec)
					);
				}
			}

			if (_mm256_testz_si256(candidates_easy_vmask, candidates_easy_vmask)) {
				candidates_easy_vmask = zero_vec;
				candidates_hard_vmask = zero_vec;
				vindex = _mm256_min_epi32(
					_mm256_add_epi32(vindex, _mm256_set1_epi32(GEAR_HASHLEN)),
					vindex_end
				);
				lanes_at_end = _mm256_cmpeq_epi32(vindex, vindex_end);
				continue;
			}

			alignas(32) uint32_t hard_bitmap_words[LANE_COUNT];
			alignas(32) uint32_t easy_bitmap_words[LANE_COUNT];
			_mm256_store_si256(reinterpret_cast<__m256i*>(hard_bitmap_words), candidates_hard_vmask);
			_mm256_store_si256(reinterpret_cast<__m256i*>(easy_bitmap_words), candidates_easy_vmask);

			alignas(32) uint32_t current_lane_positions[LANE_COUNT];
			alignas(32) uint32_t next_lane_positions[LANE_COUNT];
			_mm256_store_si256(reinterpret_cast<__m256i*>(current_lane_positions), vindex);
			std::copy(
				std::begin(current_lane_positions),
				std::end(current_lane_positions),
				std::begin(next_lane_positions)
			);

			for (uint32_t lane_i = 0; lane_i < LANE_COUNT; lane_i++) {
				if (current_lane_positions[lane_i] == lane_end_positions[lane_i]) {
					continue;
				}

				const uint64_t current_batch_end =
					static_cast<uint64_t>(current_lane_positions[lane_i]) + GEAR_HASHLEN;
				const uint64_t normal_next_pos = std::min<uint64_t>(
					current_batch_end,
					lane_end_positions[lane_i]
				);
				uint64_t desired_next_pos = normal_next_pos;
				bool lane_accepted_candidate = false;

				uint32_t candidates_easy_bits = easy_bitmap_words[lane_i];
				while (candidates_easy_bits != 0) {
					const uint32_t bit = trailing_zeros_u32(candidates_easy_bits);
					candidates_easy_bits &= candidates_easy_bits - 1;
					const uint64_t candidate_relative_pos =
						static_cast<uint64_t>(current_lane_positions[lane_i]) + bit;
					if (candidate_relative_pos < lane_candidate_floor[lane_i]) {
						continue;
					}

					const uint64_t candidate_pos = file_data_offset + candidate_relative_pos;
					const auto result_type = ((hard_bitmap_words[lane_i] >> bit) & 1u) != 0
							? CutPointCandidateType::HARD_CUT_MASK
							: CutPointCandidateType::EASY_CUT_MASK;
					if (!lane_achieved_chunk_invariance[lane_i]) {
						if (!lane_results[lane_i].empty()) {
							const auto& prev_cut_candidate = lane_results[lane_i].back();
							const uint64_t dist_with_prev = candidate_pos - prev_cut_candidate.offset;
							const bool is_prev_candidate_hard = prev_cut_candidate.type == CutPointCandidateType::HARD_CUT_MASK;
								if (is_chunk_invariance_condition_satisfied(is_prev_candidate_hard, dist_with_prev, result_type, min_block_size, avg_block_size, max_block_size)) {
								lane_achieved_chunk_invariance[lane_i] = true;
							}
						}
						lane_results[lane_i].push_back({result_type, candidate_pos});
					}
					else {
						uint64_t prev_cut_pos = lane_results[lane_i].empty() ? prev_cut_offset : lane_results[lane_i].back().offset;
						uint64_t dist_with_prev = candidate_pos - prev_cut_pos;

						while (dist_with_prev >= max_block_size) {
							const uint64_t backup_pos = find_supercdc_backup_cut(
								file_data, prev_cut_pos, avg_block_size, max_block_size, backup_mask);
							if (backup_pos < prev_cut_pos + max_block_size) {
								prev_cut_pos = backup_pos;
								lane_results[lane_i].push_back({CutPointCandidateType::SUPERCDC_BACKUP_MASK, prev_cut_pos});
							}
							else {
								prev_cut_pos += max_block_size;
								lane_results[lane_i].push_back({CutPointCandidateType::MAX_SIZE, prev_cut_pos});
							}
							dist_with_prev = candidate_pos - prev_cut_pos;
						}

						if ((result_type == CutPointCandidateType::HARD_CUT_MASK && dist_with_prev >= min_block_size) ||
							(result_type == CutPointCandidateType::EASY_CUT_MASK && dist_with_prev >= avg_block_size)) {
							lane_results[lane_i].push_back({result_type, candidate_pos});
							lane_candidate_floor[lane_i] = candidate_relative_pos + min_block_size;
							uint64_t washout_start =
								lane_candidate_floor[lane_i] >= GEAR_HASHLEN
									? lane_candidate_floor[lane_i] - GEAR_HASHLEN
									: 0;
							// Jump to the previous aligned position for better CPU load performance.
							washout_start &= ~(static_cast<uint64_t>(GEAR_HASHLEN) - 1);
							desired_next_pos = std::max<uint64_t>(normal_next_pos, washout_start);
							lane_accepted_candidate = true;
						}
					}
				}

				uint64_t next_lane_pos = normal_next_pos;
				if (lane_accepted_candidate) {
					next_lane_pos = std::min<uint64_t>(desired_next_pos, lane_end_positions[lane_i]);
				}
				next_lane_positions[lane_i] = static_cast<uint32_t>(next_lane_pos);
			}

			vindex = _mm256_load_si256(reinterpret_cast<const __m256i*>(next_lane_positions));
			candidates_easy_vmask = zero_vec;
			candidates_hard_vmask = zero_vec;
			lanes_at_end = _mm256_cmpeq_epi32(vindex, vindex_end);
		}

		consume_lane_results();
		lane_achieved_chunk_invariance.fill(false);
		lane_achieved_chunk_invariance[0] = true;

		file_data_offset += window_bytes - GEAR_HASHLEN;
		total_bytes_left -= window_bytes - GEAR_HASHLEN;
	}

	file_data_offset = file_data_offset >= GEAR_HASHLEN ? file_data_offset - GEAR_HASHLEN : 0;
	uint32_t pattern = 0;
	for (int j = 0; j < GEAR_HASHLEN && file_data_offset < file_size; j++) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[file_data_offset]];
		file_data_offset++;
	}
	lane_results[LANE_COUNT - 1].reset(file_data_offset,
		file_size - file_data_offset,
		((file_size - file_data_offset + avg_block_size - 1) /
			avg_block_size) + 2);
	while (file_data_offset < file_size) {
		pattern = (pattern << 1) + gear_common::table_32[file_data[file_data_offset]];
		if (!(pattern & easy_mask)) {
			const auto result_type = !(pattern & hard_mask)
				? CutPointCandidateType::HARD_CUT_MASK
				: CutPointCandidateType::EASY_CUT_MASK;
			lane_results[LANE_COUNT - 1].push_back({result_type, file_data_offset});
		}
		file_data_offset++;
	}

	consume_lane_results();

	while (file_size - prev_cut_offset > max_block_size) {
		const uint64_t backup_pos = find_supercdc_backup_cut(
			file_data, prev_cut_offset, avg_block_size, max_block_size, backup_mask);
		prev_cut_offset = backup_pos < prev_cut_offset + max_block_size
			? backup_pos : prev_cut_offset + max_block_size;
		cutpoints.emplace_back(prev_cut_offset);
	}
	if (prev_cut_offset < file_size) {
		cutpoints.emplace_back(file_size);
	}
}

static void cdcz_chunking_phase_one_avx2_gear_with_gather_scheduling(
	uint32_t mask,
	uint64_t avg_block_size,

	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	cdcz_chunking_phase_one_avx2_gear_scheduled_impl<false>(
		mask, avg_block_size, min_block_size, max_block_size,
		file_data, file_size, cutpoints
	);
}

// AVX2 CDCZ phase one that replaces input gathers with contiguous lane loads and an 8x8 dword transpose.
// Gear-table lookups retain the gather scheduling used by the optimization-level-one implementation.
static void cdcz_chunking_phase_one_avx2_gear_with_load_transpose(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	cdcz_chunking_phase_one_avx2_gear_scheduled_impl<true>(
		mask, avg_block_size, min_block_size, max_block_size,
		file_data, file_size, cutpoints
	);
}
#undef doGearAvx2
#endif

#if defined(__AVX512F__)
static ALWAYS_INLINE void load_and_transpose_16x8_epi32_avx512(
		const unsigned char* RESTRICT file_data,
		const uint32_t (&lane_positions)[16],
		const uint32_t (&lane_end_positions)[16],
		__m512i (&columns)[8]) {
	constexpr __mmask16 LOW_EIGHT_DWORDS = 0x00ff;
	__m512i rows[16];
	for (uint32_t lane_i = 0; lane_i < 16; lane_i++) {
		assert((lane_positions[lane_i] % GEAR_HASHLEN) == 0);
		assert((lane_end_positions[lane_i] % GEAR_HASHLEN) == 0);
		rows[lane_i] = lane_positions[lane_i] == lane_end_positions[lane_i]
			? _mm512_setzero_si512()
			: _mm512_maskz_loadu_epi32(
				LOW_EIGHT_DWORDS,
				file_data + lane_positions[lane_i]);
	}

	const __m512i pair_indices = _mm512_setr_epi32(
		0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23
	);
	const __m512i group4_low_indices = _mm512_setr_epi32(
		0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23
	);
	const __m512i group4_high_indices = _mm512_setr_epi32(
		8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31
	);
	const __m512i group8_low_indices = _mm512_setr_epi32(
		0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23
	);
	const __m512i group8_high_indices = _mm512_setr_epi32(
		8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31
	);
	const __m512i group16_low_indices = _mm512_setr_epi32(
		0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23
	);
	const __m512i group16_high_indices = _mm512_setr_epi32(
		8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31
	);

	__m512i row_pairs[8];
	for (uint32_t pair_i = 0; pair_i < 8; pair_i++) {
		row_pairs[pair_i] = _mm512_permutex2var_epi32(rows[2 * pair_i], pair_indices, rows[2 * pair_i + 1]);
	}

	__m512i row_groups4[8];
	for (uint32_t group_i = 0; group_i < 4; group_i++) {
		row_groups4[2 * group_i] = _mm512_permutex2var_epi32(
			row_pairs[2 * group_i], group4_low_indices, row_pairs[2 * group_i + 1]
		);
		row_groups4[2 * group_i + 1] = _mm512_permutex2var_epi32(
			row_pairs[2 * group_i], group4_high_indices, row_pairs[2 * group_i + 1]
		);
	}

	__m512i row_groups8[8];
	for (uint32_t half_i = 0; half_i < 2; half_i++) {
		const uint32_t input_base = 4 * half_i;
		const uint32_t output_base = 4 * half_i;
		for (uint32_t column_group_i = 0; column_group_i < 2; column_group_i++) {
			const __m512i first_rows = row_groups4[input_base + column_group_i];
			const __m512i second_rows = row_groups4[input_base + 2 + column_group_i];
			row_groups8[output_base + 2 * column_group_i] = _mm512_permutex2var_epi32(
				first_rows, group8_low_indices, second_rows
			);
			row_groups8[output_base + 2 * column_group_i + 1] = _mm512_permutex2var_epi32(
				first_rows, group8_high_indices, second_rows
			);
		}
	}

	for (uint32_t column_pair_i = 0; column_pair_i < 4; column_pair_i++) {
		columns[2 * column_pair_i] = _mm512_permutex2var_epi32(
			row_groups8[column_pair_i], group16_low_indices, row_groups8[4 + column_pair_i]
		);
		columns[2 * column_pair_i + 1] = _mm512_permutex2var_epi32(
			row_groups8[column_pair_i], group16_high_indices, row_groups8[4 + column_pair_i]
		);
	}
}

// AVX-512 CDCZ phase one that replaces input gathers with contiguous lane loads and a 16x8 dword transpose.
// Gear-table lookups retain the gather scheduling used by the optimization-level-one implementation.
static void cdcz_chunking_phase_one_avx512_gear_with_load_transpose(
	uint32_t mask,
	uint64_t avg_block_size,
	uint64_t min_block_size,
	uint64_t max_block_size,
	const unsigned char* RESTRICT file_data,
	uint64_t file_size,
	std::vector<uint64_t>& cutpoints
) {
	cdcz_chunking_phase_one_avx512_gear_impl<true, true>(
		mask, avg_block_size, min_block_size, max_block_size,
		file_data, file_size, cutpoints);
}
#endif

std::vector<std::string> Cdcz_Chunking::chunk_file(std::string file_path) {
	std::vector<std::string> hashes;
	chunk_file(file_path, [&hashes](const std::string& hash) {
		hashes.emplace_back(hash);
	});
	return hashes;
}

uint64_t Cdcz_Chunking::chunk_file(
		std::string file_path, const Chunk_Result_Consumer& consumer) {
	std::ifstream file_ptr;
	file_ptr.open(file_path, std::ios::in | std::ios::binary);
	if (!file_ptr.is_open()) {
		throw std::runtime_error("Failed to open file: " + file_path);
	}
	return chunk_stream_impl(file_ptr, consumer);
}

void Cdcz_Chunking::chunk_buffer(std::vector<std::string>& hashes,
                                  const unsigned char* data, uint64_t size) {
	MemoryInputStream view(reinterpret_cast<const char*>(data), size,
	                       MemoryInputStream::NonOwning{});
	chunk_stream_impl(view, [&hashes](const std::string& hash) {
		hashes.emplace_back(hash);
	});
}

void Cdcz_Chunking::chunk_stream(std::vector<std::string>& hashes,
                                 std::istream& stream) {
	chunk_stream_impl(stream, [&hashes](const std::string& hash) {
		hashes.emplace_back(hash);
	});
}

uint64_t Cdcz_Chunking::chunk_stream_impl(std::istream& stream,
                                          const Chunk_Result_Consumer& consumer) {
	using phase_one_function = void (*)(uint32_t, uint64_t, uint64_t, uint64_t, const unsigned char*, uint64_t, std::vector<uint64_t>&);
	phase_one_function phase_one = nullptr;
	uint32_t lane_count = 0;
	switch (simd_mode) {
		case SIMD_Mode::NONE: {
			lane_count = 1;
			phase_one = cdcz_chunking_phase_one_serial;
			break;
		}
	#if defined(__AVX2__)
		case SIMD_Mode::AVX256: {
			lane_count = 8;
			switch (optimization_level) {
				case 1:
					phase_one = cdcz_chunking_phase_one_avx2_gear_with_gather_scheduling;
					break;
				case 2:
					phase_one = cdcz_chunking_phase_one_avx2_gear_with_load_transpose;
					break;
				default:
					phase_one = cdcz_chunking_phase_one_avx2_gear;
					break;
			}
			break;
		}
	#endif
	#if defined(__AVX512F__)
		case SIMD_Mode::AVX512: {
			lane_count = 16;
			switch (optimization_level) {
				case 1:
					phase_one = cdcz_chunking_phase_one_avx512_gear_with_gather_scheduling;
					break;
				case 2:
					phase_one = cdcz_chunking_phase_one_avx512_gear_with_load_transpose;
					break;
				default:
					phase_one = cdcz_chunking_phase_one_avx512_gear;
					break;
			}
			break;
		}
	#endif
		default:
			std::cout << "SIMD mode unsupported for chosen chunking technique" << std::endl;

			exit(1);
	}

	const uint64_t file_size = get_file_size(&stream);
	const CdczWindowLayout maximum_window =
		make_cdcz_window_layout(CDCZ_WINDOW_SIZE, lane_count);
	if (max_block_size >= maximum_window.window_bytes) {
		throw std::runtime_error(
			"CDCZ maximum chunk size must be smaller than its processing window");
	}
	const uint64_t window_capacity =
		std::min(file_size, maximum_window.window_bytes);

	using aligned_buffer = std::unique_ptr<unsigned char, decltype(&aligned_free_64)>;
	aligned_buffer file_data_owner(
		static_cast<unsigned char*>(aligned_alloc_64(window_capacity)),
		&aligned_free_64
	);
	if (!file_data_owner && window_capacity != 0) {
		printf("Error: allocate aligned file buffer failed, exit\n");
		exit(2);
	}
	unsigned char* const file_data = file_data_owner.get();
	std::vector<uint64_t> cutpoints;

	// mask was made for 64bits on the most significant bits, shift and cast to 32bit
	const uint32_t avg_mask = static_cast<uint32_t>(mask >> 32);
#ifndef NDEBUG
	const CdczMasks debug_masks = make_level_one_masks(avg_mask, avg_block_size);
	const uint32_t hard_mask = debug_masks.hard;
	const uint32_t easy_mask = debug_masks.easy;
	const uint32_t backup_mask = debug_masks.backup;
#endif

	uint64_t emitted_chunks = 0;
	uint64_t global_offset = 0;
	while (global_offset < file_size) {
		const uint64_t bytes_remaining = file_size - global_offset;
		const uint64_t bytes_in_window =
			std::min(window_capacity, bytes_remaining);
		const bool final_window = bytes_in_window == bytes_remaining;

		stream.clear();
		stream.seekg(static_cast<std::streamoff>(global_offset),
			std::ios_base::beg);
		if (!stream || !read_exact(stream,
				reinterpret_cast<char*>(file_data), bytes_in_window)) {
			throw std::runtime_error(
				"Failed to read CDCZ processing window");
		}

		cutpoints.clear();
		const auto begin_chunking =
			std::chrono::high_resolution_clock::now();
		phase_one(avg_mask, avg_block_size, min_block_size, max_block_size,
			file_data, bytes_in_window, cutpoints);
		const auto end_chunking =
			std::chrono::high_resolution_clock::now();
		total_time_chunking += (end_chunking - begin_chunking);

		const uint64_t safe_cut_limit = final_window
			? bytes_in_window : bytes_in_window - max_block_size;
		uint64_t prev_cut_offset = 0;
		for (uint64_t cutpoint : cutpoints) {
			if (cutpoint > safe_cut_limit) {
				break;
			}
			if (cutpoint <= prev_cut_offset || cutpoint > bytes_in_window) {
				throw std::runtime_error(
					"CDCZ produced a non-monotonic cutpoint");
			}
#ifndef NDEBUG
			// DEBUG: serially check next chunk size, crash if there is a mismatch
			auto debug_curr_pos = prev_cut_offset;
			uint64_t debug_backup_pos = std::numeric_limits<uint64_t>::max();
			uint32_t hash = 0;
			for (; debug_curr_pos < bytes_in_window; debug_curr_pos++) {
				hash = (hash << 1) + gear_common::table_32[file_data[debug_curr_pos]];
				const uint64_t debug_chunk_size = debug_curr_pos - prev_cut_offset;
				if (debug_chunk_size >= avg_block_size && debug_chunk_size < max_block_size &&
					debug_backup_pos == std::numeric_limits<uint64_t>::max() && !(hash & backup_mask)) debug_backup_pos = debug_curr_pos;
				const bool normalized_match =
					(debug_chunk_size >= min_block_size && debug_chunk_size < avg_block_size && !(hash & hard_mask)) ||
					(debug_chunk_size >= avg_block_size && !(hash & easy_mask));
				if (debug_chunk_size == max_block_size) {
					if (debug_backup_pos != std::numeric_limits<uint64_t>::max()) debug_curr_pos = debug_backup_pos;
					break;
				}
				if (normalized_match) break;
			}
			uint64_t debug_chunk_size = debug_curr_pos - prev_cut_offset;
#endif

			uint64_t chunk_size = cutpoint - prev_cut_offset;

#ifndef NDEBUG
			if (chunk_size != debug_chunk_size) {
				fprintf(stderr, "FIXING BAD CHUNK WITH SERIAL VERSION!\n");
				chunk_size = debug_chunk_size;
				cutpoint = debug_curr_pos;
			}
#endif

			File_Chunk new_chunk{ chunk_size };
			memcpy(new_chunk.get_data(), file_data + prev_cut_offset, chunk_size);
			if (!disable_hashing) {
				auto begin_hashing = std::chrono::high_resolution_clock::now();
				hash_method->hash_chunk(new_chunk);
				auto end_hashing = std::chrono::high_resolution_clock::now();
				total_time_hashing += (end_hashing - begin_hashing);
			}
			const std::string hash_record = new_chunk.to_string();
			consumer(hash_record);
			emitted_chunks++;

			prev_cut_offset = cutpoint;
		}

		if (prev_cut_offset == 0) {
			throw std::runtime_error(
				"CDCZ processing window made no forward progress");
		}
		global_offset += prev_cut_offset;
	}
	return emitted_chunks;
}

uint64_t Cdcz_Chunking::find_cutpoint(char* data, uint64_t size) {
	// CDCZ chunks whole files in chunk_file; this applies the same rules to a
	// single buffer.
	const CdczMasks masks = make_level_one_masks(
		static_cast<uint32_t>(mask >> 32), avg_block_size);
	return cdcz_serial_cut(reinterpret_cast<const unsigned char*>(data), 0,
		size, masks, min_block_size, avg_block_size, max_block_size,
		input_ends_in_buffer);
}
