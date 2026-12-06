from .lightweight_engine import run


def run_simulation(config):
    # JuPedSim remains an optional future adapter; development stays reliable.
    return run(config)
