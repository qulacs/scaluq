import scaluq as sq

info = sq.get_profile_info()
print(f"Using {info['host_parallel_threshold_bytes']} bytes ({info['threshold_source']})")

space = "default" if info["default_backend"] == "host" else "host"
state = sq.StateVector(14, space=space)
sq.gate.X(0).update_quantum_state(state)
print(state.get_amplitude_at(1))
