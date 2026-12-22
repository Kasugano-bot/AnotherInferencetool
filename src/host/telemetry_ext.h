#pragma once

#include "ait/host.h"
#include "ait/json.h"

namespace ait::host {

// Increment total handled request count atomically on TelemetryCollector.
void telemetry_record_request(TelemetryCollector& collector);

// Update NVMe io_uring cache hit rate on TelemetryCollector.
void telemetry_update_io_uring_hit_rate(TelemetryCollector& collector, double hit_rate);

// Produce canonical docs/TELEMETRY_API.md JSON from TelemetryCollector's latest snapshot.
JsonValue telemetry_snapshot_enriched_json(const TelemetryCollector& collector);

}  // namespace ait::host
