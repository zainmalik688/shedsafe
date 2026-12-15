"""Task queue: splits the job into fixed-size tasks and hands them to workers."""
from collections import deque


class Job:
    def __init__(self, total_images, task_size):
        self.tasks = {}
        for task_id, start in enumerate(range(0, total_images, task_size)):
            self.tasks[task_id] = (start, min(start + task_size, total_images))
        self.pending = deque(self.tasks)
        self.assigned = {}  # task_id -> worker currently working on it
        self.done = {}  # task_id -> worker that finished it

    def next_task(self, worker):
        """Return the next task id for this worker, or None if nothing is waiting."""
        if not self.pending:
            return None
        task_id = self.pending.popleft()
        self.assigned[task_id] = worker
        return task_id

    @property
    def finished(self):
        return len(self.done) == len(self.tasks)
