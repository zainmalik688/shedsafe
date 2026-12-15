"""Task queue: splits the job into fixed-size tasks, hands them to workers and remembers progress."""
from collections import deque


class Job:
    def __init__(self, total_images, task_size):
        self.tasks = {}
        for task_id, start in enumerate(range(0, total_images, task_size)):
            self.tasks[task_id] = (start, min(start + task_size, total_images))
        self.progress = {task_id: start for task_id, (start, _) in self.tasks.items()}  # first image not saved yet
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

    def owns(self, task_id, worker):
        return self.assigned.get(task_id) == worker

    def save_progress(self, task_id, worker, count):
        """Record that labels for the next `count` images of the task were saved (a checkpoint)."""
        if not self.owns(task_id, worker):
            return False
        self.progress[task_id] += count
        return True

    def release(self, task_id):
        """Give the task back to the queue. It continues from its saved progress, before any new task."""
        del self.assigned[task_id]
        self.pending.appendleft(task_id)

    def tasks_of(self, worker):
        return [task_id for task_id, owner in self.assigned.items() if owner == worker]

    def complete(self, task_id, worker):
        """Mark a task done. Only the worker it was given to can finish it, and only once."""
        if not self.owns(task_id, worker):
            return False
        del self.assigned[task_id]
        self.done[task_id] = worker
        self.progress[task_id] = self.tasks[task_id][1]
        return True

    @property
    def finished(self):
        return len(self.done) == len(self.tasks)
