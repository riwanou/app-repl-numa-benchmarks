// Read bandwidth of one reader per cpu, each reading random 4 KiB pages, like fio.
// Without argument every reader has its own buffer, with "shared" all readers
// read the same buffer (like fio's file). Prints the total in GB/s.
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BUFFER_SIZE (1UL << 30)
#define PAGE_SIZE 4096
#define NR_PAGES (BUFFER_SIZE / PAGE_SIZE)
#define WORDS_PER_PAGE (PAGE_SIZE / sizeof(uint64_t))
#define SECONDS 10

static uint64_t *alloc_buffer(void)
{
	uint64_t *buffer = aligned_alloc(PAGE_SIZE, BUFFER_SIZE);

	memset(buffer, 1, BUFFER_SIZE);
	return buffer;
}

static uint64_t read_page(uint64_t *buffer, unsigned long page)
{
	uint64_t *words = buffer + page * WORDS_PER_PAGE;
	uint64_t sum = 0;

	for (unsigned long i = 0; i < WORDS_PER_PAGE; i++)
		sum += words[i];
	return sum;
}

int main(int argc, char **argv)
{
	int shared = argc > 1 && strcmp(argv[1], "shared") == 0;
	uint64_t *shared_buffer = NULL;
	unsigned long pages_read = 0;
	uint64_t sum = 0;

	if (shared)
		shared_buffer = alloc_buffer();

#pragma omp parallel reduction(+ : pages_read, sum)
	{
		uint64_t *buffer = shared ? shared_buffer : alloc_buffer();
		unsigned int seed = omp_get_thread_num();
		double end;

		/* every reader starts once all buffers are filled */
#pragma omp barrier
		end = omp_get_wtime() + SECONDS;
		while (omp_get_wtime() < end) {
			unsigned long page = rand_r(&seed) % NR_PAGES;

			sum += read_page(buffer, page);
			pages_read++;
		}
	}

	printf("%.1f\n", (double)pages_read * PAGE_SIZE / SECONDS / 1e9);
	/* using the sum keeps the compiler from dropping the reads */
	return sum == 42;
}
