"""Shared execution and valuation decomposition for token-addressed restore."""

BUCKETS = (16,32,64,128,256,512,1024,2048,4096,8192)


def restore_segments(length, max_tokens=8192):
    if type(length) is not int or length < 0:
        raise ValueError('Restore length must be a nonnegative integer')
    if type(max_tokens) is not int or not 1 <= max_tokens <= BUCKETS[-1]:
        raise ValueError('Segment limit must be within [1,8192]')
    result = []
    for start in range(0,length,max_tokens):
        size = min(max_tokens,length-start)
        bucket = next(b for b in BUCKETS if b>=size)
        result.append((start,size,bucket))
    return tuple(result)
