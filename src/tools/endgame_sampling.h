#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace endgame_tool {

// Select at most `cap` entries while meeting an exact counterfactual quota when
// both origins have enough supply. `input` is expected to have been shuffled by
// the caller. The selected bitmap is important: the backfill pass must not add
// an entry already taken by the quota pass.
template <typename T, typename IsCounterfactual>
std::vector<T> sample_with_origin_quota(const std::vector<T>& input,
                                        size_t cap,
                                        size_t wanted_counterfactual,
                                        IsCounterfactual is_counterfactual) {
    const size_t target = std::min(cap, input.size());
    wanted_counterfactual = std::min(wanted_counterfactual, target);
    const size_t wanted_on_policy = target - wanted_counterfactual;

    std::vector<T> output;
    output.reserve(target);
    std::vector<bool> selected(input.size(), false);
    size_t took_counterfactual = 0;
    size_t took_on_policy = 0;

    for (size_t i = 0; i < input.size() && output.size() < target; ++i) {
        const bool counterfactual = is_counterfactual(input[i]);
        if (counterfactual) {
            if (took_counterfactual >= wanted_counterfactual) continue;
            ++took_counterfactual;
        } else {
            if (took_on_policy >= wanted_on_policy) continue;
            ++took_on_policy;
        }
        selected[i] = true;
        output.push_back(input[i]);
    }

    // One origin may be short. Fill the remaining capacity from unselected
    // entries of either origin, retaining the caller's random order.
    for (size_t i = 0; i < input.size() && output.size() < target; ++i) {
        if (selected[i]) continue;
        output.push_back(input[i]);
    }
    return output;
}

// Retain complete decision groups under a record budget. The input's first
// occurrence order defines the random group order, so callers can shuffle once
// before invoking this. The result never splits a root. It may fall slightly
// below cap when the next whole group does not fit.
template <typename T, typename RootId>
std::vector<T> sample_complete_groups(const std::vector<T>& input,
                                      size_t cap,
                                      RootId root_id) {
    std::vector<std::vector<T>> groups;
    std::unordered_map<uint64_t, size_t> index;
    index.reserve(input.size());
    for (const T& entry : input) {
        const uint64_t id = static_cast<uint64_t>(root_id(entry));
        auto [it, inserted] = index.emplace(id, groups.size());
        if (inserted) groups.emplace_back();
        groups[it->second].push_back(entry);
    }

    const size_t target = std::min(cap, input.size());
    std::vector<T> output;
    output.reserve(target);
    for (const auto& group : groups) {
        if (!output.empty() && output.size() + group.size() > target) continue;
        if (output.empty() && group.size() > target) {
            // A pathological cap smaller than one legal action set should not
            // silently erase the horizon. Completeness wins over the cap.
            output.insert(output.end(), group.begin(), group.end());
            break;
        }
        output.insert(output.end(), group.begin(), group.end());
        if (output.size() == target) break;
    }
    return output;
}

}  // namespace endgame_tool
