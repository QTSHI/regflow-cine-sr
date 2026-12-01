"""Small work-stealing pool for independent GPU inference jobs."""
import concurrent.futures
import queue


def run_dynamic(gpus, tasks, run_one):
    pending = queue.Queue()
    for task in tasks:
        pending.put(task)

    def consume(gpu):
        while True:
            try:
                task = pending.get_nowait()
            except queue.Empty:
                return
            run_one(gpu, task)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(consume, gpu) for gpu in gpus]
        for future in futures:
            future.result()
