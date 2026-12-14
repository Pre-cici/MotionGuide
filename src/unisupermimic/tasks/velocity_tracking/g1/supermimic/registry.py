"""Register the velocity task without changing Motion task configuration."""

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg

from .env import make_velocity_env

registry.register_env_config("G1SuperMimicVelocity", ManagerBasedRlEnvCfg)
for backend in ("mujoco", "mjwarp"):
    registry.register_env("G1SuperMimicVelocity", make_velocity_env, sim_backend=backend)
