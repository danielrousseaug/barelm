#pragma once
#include <cstdio>
#include <cstdlib>

// Unlike assert, stays on in optimized builds.
#define CHECK(cond, ...)                                             \
    do {                                                             \
        if (!(cond)) {                                               \
            std::fprintf(stderr, "FAILED %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                       \
            std::fprintf(stderr, "\n");                              \
            std::exit(1);                                            \
        }                                                            \
    } while (0)
