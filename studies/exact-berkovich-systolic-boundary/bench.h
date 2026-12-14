// SPDX-License-Identifier: Apache-2.0
#ifndef STUDY_BENCH_H
#define STUDY_BENCH_H

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Time the serial kernel only. Keep timing outside the proof transcript. */
static int report_rate(const char *kernel, clock_t start, uint64_t count,
                       uint64_t checksum) {
    clock_t end = clock();
    if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start ||
        count < 1000000 || count > UINT64_MAX / CLOCKS_PER_SEC) {
        fputs("invalid benchmark interval or count\n", stderr);
        return EXIT_FAILURE;
    }
    uint64_t rate = count * CLOCKS_PER_SEC / (uint64_t)(end - start);
    printf("%s count=%" PRIu64 " checksum=%" PRIu64 " checks/s=%" PRIu64 "\n",
           kernel, count, checksum, rate);
    return rate >= 1000000 ? EXIT_SUCCESS : EXIT_FAILURE;
}

#endif
