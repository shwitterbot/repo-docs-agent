# Events

Telemetry events require a case-sensitive `event_type` field.
The event batch size is limited to 100 events.
Events are buffered in memory until the batch is flushed.
The SDK does not persist events across process restarts.
