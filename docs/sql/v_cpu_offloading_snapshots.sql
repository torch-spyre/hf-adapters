CREATE VIEW IF NOT EXISTS spyre_v2.v_cpu_offloading_snapshots AS
WITH observations AS
(
    SELECT
        toDateOrNull(run_props['snapshot_date']) AS snapshot_date,
        subject AS adapter,
        run_id,
        toUInt64OrZero(run_props['gha_run_id']) AS workflow_run,
        toUInt32OrZero(run_props['gha_run_attempt']) AS attempt,
        toUInt32OrZero(run_props['adapter_count']) AS adapter_count,
        if(run_props['audit_status'] = 'unknown', NULL, run_props['cpu_ops']) AS cpu_ops
    FROM spyre_v2.v_capability_results
    WHERE component = 'hf-adapters-source-audit'
      AND test_type = 'model_support'
      AND name = 'cpu_offloading_declarations'
      AND snapshot_date IS NOT NULL
      AND workflow_run > 0
      AND attempt > 0
), complete AS
(
    SELECT snapshot_date, run_id, workflow_run, attempt
    FROM observations
    GROUP BY snapshot_date, run_id, workflow_run, attempt
    HAVING min(adapter_count) = max(adapter_count)
       AND uniqExact(adapter) = max(adapter_count)
), latest AS
(
    SELECT
        snapshot_date,
        argMax(tuple(run_id, attempt), tuple(workflow_run, attempt)) AS selected
    FROM complete
    GROUP BY snapshot_date
)
SELECT
    assumeNotNull(observations.snapshot_date) AS snapshot_date,
    observations.adapter AS adapter,
    tupleElement(any(tuple(observations.cpu_ops)), 1) AS cpu_ops
FROM observations
INNER JOIN latest
    ON observations.snapshot_date = latest.snapshot_date
   AND observations.run_id = tupleElement(latest.selected, 1)
   AND observations.attempt = tupleElement(latest.selected, 2)
GROUP BY observations.snapshot_date, observations.adapter;
