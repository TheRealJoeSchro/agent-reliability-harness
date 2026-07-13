"""Results destinations (sinks): anything that receives or displays harness results.

Strict boundary: adapters wrap agents-under-test (task in, structured answer out);
integrations receive results. Phoenix and any future sinks live here, never in adapters.
"""