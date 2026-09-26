#pragma once

#include <cstddef>
#include <cstring>

// Rewrite n rows stored `from_width` floats apart so they sit `to_width`
// floats apart, keeping each row's leading to_width values (append-only tensor
// versioning: an older layout is a prefix of the newer one). In place; forward
// order is safe because every destination precedes its source.
inline void compact_rows(float* rows, int n, int from_width, int to_width) {
    if (to_width >= from_width) return;
    for (int i = 1; i < n; ++i)
        std::memmove(rows + static_cast<size_t>(i) * to_width,
                     rows + static_cast<size_t>(i) * from_width,
                     static_cast<size_t>(to_width) * sizeof(float));
}
