#pragma once
// prompt_split.h: prompt chunk boundaries that match stock llama-server, so the
// recurrent-layer hidden states (and thus greedy tokens) match a plain llama-server run.
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace saint {

// server-context.cpp lines ~4490-4515: after adding a prompt token, end the chunk when
// rem = n_tokens - added equals min(n_batch, 4 + n_ubatch) or min(n_batch, 4), or when
// the chunk itself reached n_batch tokens. Returns [start, end) ranges, contiguous from 0.
inline std::vector<std::pair<size_t, size_t>> prompt_chunks(size_t n_tokens, size_t n_batch, size_t n_ubatch) {
    std::vector<std::pair<size_t, size_t>> chunks;
    if (n_tokens == 0 || n_batch == 0) return chunks;
    size_t start = 0;
    for (size_t i = 0; i < n_tokens; ++i) {
        const size_t added = i + 1 - start;
        const size_t rem = n_tokens - (i + 1);
        if (added == n_batch || rem == std::min(n_batch, (size_t) 4 + n_ubatch) || rem == std::min(n_batch, (size_t) 4)) {
            chunks.push_back(std::make_pair(start, i + 1));
            start = i + 1;
        }
    }
    if (start < n_tokens) chunks.push_back(std::make_pair(start, n_tokens));
    return chunks;
}

}  // namespace saint