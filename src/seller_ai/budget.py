"""Deadline for blocking tools and provider calls. Late results are discarded."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


class DeadlineExceeded(TimeoutError):
    pass


def within_deadline(deadline, function, *args):
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise DeadlineExceeded("Execution time budget exhausted")
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(function, *args)
    try:
        try:
            return future.result(timeout=remaining)
        except TimeoutError as exc:
            if future.done() and perf_counter() < deadline:
                raise
            raise DeadlineExceeded("Execution time budget exhausted") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
