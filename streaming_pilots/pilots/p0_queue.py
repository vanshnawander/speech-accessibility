"""No-op pilot. Submitting it runs slurm/pilot.sbatch's queue filler (fill_queue at job start and
end), which starts queued jobs from slurm/queue/ in free GPU slots. Used when the running jobs were
submitted before the filler existed, so nothing else would start the queue."""
print('p0_queue: queue filler triggered')
