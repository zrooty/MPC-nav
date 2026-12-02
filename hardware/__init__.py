"""Hardware / SITL interface layer (MAVLink).

- ``driver_config`` — user-editable SITL / hardware driver parameters.
- ``mavlink_io`` — MAVLink connection, mode encoding/decoding, actuator mapping,
  and telemetry/sender threads.
- ``mavlink_driver`` — lateral guidance orchestrator (reuses :mod:`mpc_nav`
  controllers and re-exports ``driver_config`` / ``mavlink_io`` for callers).
- ``rtl_monitor`` — standalone RTL / loiter cross-track monitor.
"""
