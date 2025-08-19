from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from legged_gym.utils.task_registry import task_registry

from .base.host_ground import LeggedRobot as LeggedRobotGround
from legged_gym.envs.g1.g1_config_ground import G1Cfg as G1CfgGround
from legged_gym.envs.g1.g1_config_ground import G1CfgPPO as G1CfgPPOGround

from .base.host_platform import LeggedRobot as LeggedRobotPlatform
from legged_gym.envs.g1.g1_config_platform import G1Cfg as G1CfgPlatform
from legged_gym.envs.g1.g1_config_platform import G1CfgPPO as G1CfgPPOPlatform

from .base.host_wall import LeggedRobot as LeggedRobotWall
from legged_gym.envs.g1.g1_config_wall import G1Cfg as G1WallCfgWall
from legged_gym.envs.g1.g1_config_wall import G1CfgPPO as G1WallCfgPPOWall

from .base.host_slope import LeggedRobot as LeggedRobotSlope
from legged_gym.envs.g1.g1_config_slope import G1Cfg as G1CfgSlope
from legged_gym.envs.g1.g1_config_slope import G1CfgPPO as G1CfgPPOSlope

from .base.host_ground_prone import LeggedRobot as LeggedRobotGroundProne
from legged_gym.envs.g1.g1_config_ground_prone import G1Cfg as G1CfgGroundProne
from legged_gym.envs.g1.g1_config_ground_prone import G1CfgPPO as G1CfgPPOGroundProne

from legged_gym.envs.h1.h1_config_ground import H1Cfg as H1CfgGround
from legged_gym.envs.h1.h1_config_ground import H1CfgPPO as H1CfgPPOGround

from .base.host_oneleg_stand import LeggedRobot as LeggedRobotOneLegStand
from legged_gym.envs.g1.g1_config_oneleg_stand import G1Cfg as G1CfgOneLegStand
from legged_gym.envs.g1.g1_config_oneleg_stand import G1CfgPPO as G1CfgPPOOneLegStand

from .base.host_oneleg_25dof import LeggedRobot as LeggedRobotOneLeg25dof
from legged_gym.envs.g1.g1_config_oneleg_25dof import G1Cfg as G1CfgOneLeg25dof
from legged_gym.envs.g1.g1_config_oneleg_25dof import G1CfgPPO as G1CfgPPOOneLeg25dof


from .base.host_board_stand import LeggedRobot as LeggedRobotBoardStand
from legged_gym.envs.g1.g1_config_board_stand import G1Cfg as G1CfgBoardStand
from legged_gym.envs.g1.g1_config_board_stand import G1CfgPPO as G1CfgPPOBoardStand

from .base.host_amp_ground import LeggedRobot as LeggedRobotAMPGround
from legged_gym.envs.g1.g1_amp_config_ground import G1Cfg as G1AmpCfgGround
from legged_gym.envs.g1.g1_amp_config_ground import G1CfgPPO as G1AmpCfgPPOGround

from .base.host_amp_board_push import LeggedRobot as LeggedRobotAMPBoardPush
from legged_gym.envs.g1.g1_config_amp_board_push import G1Cfg as G1AmpCfgBoardPush
from legged_gym.envs.g1.g1_config_amp_board_push import G1CfgPPO as G1AmpCfgPPOBoardPush

from .base.host_amp_step_onto_board import LeggedRobot as LeggedRobotAMPStepOntoBoard
from legged_gym.envs.g1.g1_config_amp_step_onto_board import G1Cfg as G1AmpCfgStepOntoBoard
from legged_gym.envs.g1.g1_config_amp_step_onto_board import G1CfgPPO as G1AmpCfgPPOStepOntoBoard

from .base.host_amp_multi_task import LeggedRobot as LeggedRobotAMPMultiTask
from legged_gym.envs.g1.g1_config_amp_multi_task import G1Cfg as G1AmpCfgMultiTask
from legged_gym.envs.g1.g1_config_amp_multi_task import G1CfgPPO as G1AmpCfgPPOMultiTask

from legged_gym.envs.g1.g1_config_amp_vae_multi_task import G1Cfg as G1AmpVAECfgMultiTask
from legged_gym.envs.g1.g1_config_amp_vae_multi_task import G1CfgPPO as G1AmpVAECfgPPOMultiTask

from .base.host_amp_mount_on_board import LeggedRobot as LeggedRobotAMPMountOnBoard
from legged_gym.envs.g1.g1_config_amp_mount_on_board import G1Cfg as G1AmpCfgMountOnBoard
from legged_gym.envs.g1.g1_config_amp_mount_on_board import G1CfgPPO as G1AmpCfgPPOMount

from .base.host_rl_mount_on_board import LeggedRobot as LeggedRobotRLMountOnBoard
from legged_gym.envs.g1.g1_config_rl_mount_on_board import G1Cfg as G1RLCfgMountOnBoard
from legged_gym.envs.g1.g1_config_rl_mount_on_board import G1CfgPPO as G1RLCfgPPOMount

task_registry.register( "g1_ground", LeggedRobotGround, G1CfgGround(), G1CfgPPOGround())
task_registry.register( "g1_platform", LeggedRobotPlatform, G1CfgPlatform(), G1CfgPPOPlatform())
task_registry.register( "g1_wall", LeggedRobotWall, G1WallCfgWall(), G1WallCfgPPOWall())
task_registry.register( "g1_slope", LeggedRobotSlope, G1CfgSlope(), G1CfgPPOSlope())
task_registry.register( "g1_ground_prone", LeggedRobotGroundProne, G1CfgGroundProne(), G1CfgPPOGroundProne())
task_registry.register( "h1_ground", LeggedRobotGround, H1CfgGround(), H1CfgPPOGround())
task_registry.register( "g1_oneleg_stand", LeggedRobotOneLegStand, G1CfgOneLegStand(), G1CfgPPOOneLegStand())
task_registry.register( "g1_oneleg_25dof", LeggedRobotOneLeg25dof, G1CfgOneLeg25dof(), G1CfgPPOOneLeg25dof())
task_registry.register( "g1_board_stand", LeggedRobotBoardStand, G1CfgBoardStand(), G1CfgPPOBoardStand())
task_registry.register( "g1_amp_ground", LeggedRobotAMPGround, G1AmpCfgGround(), G1AmpCfgPPOGround())
task_registry.register( "g1_amp_board_push", LeggedRobotAMPBoardPush, G1AmpCfgBoardPush(), G1AmpCfgPPOBoardPush())
task_registry.register( "g1_amp_step_onto_board", LeggedRobotAMPStepOntoBoard, G1AmpCfgStepOntoBoard(), G1AmpCfgPPOStepOntoBoard())
task_registry.register( "g1_amp_multi_task", LeggedRobotAMPMultiTask, G1AmpCfgMultiTask(), G1AmpCfgPPOMultiTask())
task_registry.register( "g1_amp_vae_multi_task", LeggedRobotAMPMultiTask, G1AmpVAECfgMultiTask(), G1AmpVAECfgPPOMultiTask())
task_registry.register( "g1_amp_mount_on_board", LeggedRobotAMPMountOnBoard, G1AmpCfgMountOnBoard(), G1AmpCfgPPOMount())
task_registry.register( "g1_rl_mount_on_board", LeggedRobotRLMountOnBoard, G1RLCfgMountOnBoard(), G1RLCfgPPOMount())