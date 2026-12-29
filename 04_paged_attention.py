import math
from collections import deque

import torch

BLOCK_SIZE = 16
TOTAL_BLOCKS = 64
TOTAL_SLOTS = BLOCK_SIZE * TOTAL_BLOCKS
MAX_CONTEXT = 256

# Small attention head for the demonstration
HEAD_DIM = 8

REQUESTS = {
    "A": 80,
    "B": 130,
    "C": 33,
    "D": 190,
    "E": 64,
    "F": 97,
    "G": 55,
    "H": 112
}


class PagedKVPool:

    def __init__(self):

        self.free_blocks = deque(range(TOTAL_BLOCKS))
        self.block_tables = {}
        self.lengths = {}

        self.keys = torch.zeros(
            TOTAL_BLOCKS, BLOCK_SIZE, HEAD_DIM
        )

        self.values = torch.zeros_like(self.keys)

    def add_request(self, request_id):

        self.block_tables[request_id] = []
        self.lengths[request_id] = 0

    def append_token(self, request_id, key, value):

        position = self.lengths[request_id]

        logical_block = position // BLOCK_SIZE
        offset = position % BLOCK_SIZE

        # Allocate a new physical block when required
        if offset == 0:

            if not self.free_blocks:
                raise RuntimeError("KV block pool exhausted")

            physical_block = self.free_blocks.popleft()

            self.block_tables[request_id].append(
                physical_block
            )

        physical_block = self.block_tables[
            request_id
        ][logical_block]

        self.keys[physical_block, offset] = key
        self.values[physical_block, offset] = value

        self.lengths[request_id] += 1

    def gather(self, request_id):

        blocks = self.block_tables[request_id]
        length = self.lengths[request_id]

        keys = self.keys[blocks].reshape(-1, HEAD_DIM)
        values = self.values[blocks].reshape(-1, HEAD_DIM)

        return keys[:length], values[:length]

    def release(self, request_id):

        blocks = self.block_tables.pop(request_id)

        # Return blocks to the available pool
        self.free_blocks.extendleft(reversed(blocks))

        del self.lengths[request_id]

        return blocks

    def stats(self):

        used = sum(self.lengths.values())

        allocated = (
            TOTAL_BLOCKS - len(self.free_blocks)
        ) * BLOCK_SIZE

        return {
            "active_requests": len(self.lengths),
            "used_tokens": used,
            "allocated_slots": allocated,
            "unused_allocated_slots": allocated - used,
            "free_slots": TOTAL_SLOTS - allocated
        }

torch.manual_seed(42)

# Synthetic K/V tensors for correctness testing
reference = {
    request_id: (
        torch.randn(length, HEAD_DIM),
        torch.randn(length, HEAD_DIM)
    )
    for request_id, length in REQUESTS.items()
}


def run_paged(request_ids):

    pool = PagedKVPool()

    for request_id in request_ids:
        pool.add_request(request_id)

    max_length = max(
        REQUESTS[r] for r in request_ids
    )

    # Interleave sequence growth across requests
    for position in range(max_length):

        for request_id in request_ids:

            if position < REQUESTS[request_id]:

                k, v = reference[request_id]

                pool.append_token(
                    request_id,
                    k[position],
                    v[position]
                )

    return pool


def print_stats(label, stats):

    print(f"\n{label}")

    for key, value in stats.items():
        print(f"{key}: {value}")

print("TOTAL KV CACHE CAPACITY:", TOTAL_SLOTS)

# Fixed contiguous reservation
max_fixed_requests = TOTAL_SLOTS // MAX_CONTEXT

fixed_requests = list(REQUESTS)[:max_fixed_requests]

fixed_used = sum(
    REQUESTS[r] for r in fixed_requests
)

fixed_allocated = len(fixed_requests) * MAX_CONTEXT

print_stats("FIXED CONTIGUOUS RESERVATION", {
    "active_requests": len(fixed_requests),
    "used_tokens": fixed_used,
    "allocated_slots": fixed_allocated,
    "unused_allocated_slots": fixed_allocated - fixed_used,
    "free_slots": TOTAL_SLOTS - fixed_allocated
})

# Fair comparison: same four requests
same_requests_pool = run_paged(fixed_requests)

print_stats(
    "PAGED ALLOCATION - SAME REQUESTS",
    same_requests_pool.stats()
)

# Test all eight requests
pool = run_paged(list(REQUESTS))

print_stats(
    "PAGED ALLOCATION - ALL REQUESTS",
    pool.stats()
)

print("\nPHYSICAL BLOCK TABLES")

for request_id, blocks in pool.block_tables.items():

    print(
        f"Request {request_id}: "
        f"{pool.lengths[request_id]} tokens -> {blocks}"
    )

# Validate attention computation for Request B

request_id = "B"

dense_k, dense_v = reference[request_id]

paged_k, paged_v = pool.gather(request_id)

query = torch.randn(HEAD_DIM)


def attention(q, k, v):

    scores = (k @ q) / math.sqrt(HEAD_DIM)
    weights = torch.softmax(scores, dim=0)

    return weights @ v


dense_output = attention(
    query, dense_k, dense_v
)

paged_output = attention(
    query, paged_k, paged_v
)

print("\nATTENTION CORRECTNESS")

print(
    "Identical K tensors:",
    torch.equal(dense_k, paged_k)
)

print(
    "Identical V tensors:",
    torch.equal(dense_v, paged_v)
)

print(
    "Matching attention output:",
    torch.allclose(dense_output, paged_output)
)

# Release a completed request
print("\nBLOCK RECLAMATION")

released = pool.release("B")

print("Released blocks:", released)
print("Available physical blocks:", len(pool.free_blocks))

# Allocate blocks for a new request
pool.add_request("I")

for _ in range(64):

    pool.append_token(
        "I",
        torch.randn(HEAD_DIM),
        torch.randn(HEAD_DIM)
    )

print("Request I block table:", pool.block_tables["I"])

print(
    "Reused released blocks:",
    set(pool.block_tables["I"]).issubset(
        set(released)
    )
)
