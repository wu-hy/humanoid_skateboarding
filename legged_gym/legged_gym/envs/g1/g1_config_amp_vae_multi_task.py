from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

import glob
MOTION_FILES = glob.glob('../datasets/g1_motion/skateboarding/push_and_mount/*')
class G1Cfg( LeggedRobotCfg ):
    class init_state( LeggedRobotCfg.init_state ):
        pos = [[0.0, 0.0, 0.82],[0.0, 0.0, 0.82]] # x,y,z [m] 0.8
        # rot = [0.0, 0, -0.707, 0.707] # x,y,z,w [quat]
        rot = [[0.0, 0, 0, 1],[0.0, 0, 0, 1]] # x,y,z,w [quat]


        # ################## still standing pose ####################
        # target_joint_angles = { # = target angles [rad] when action = 0.0
        #    'left_hip_yaw_joint' : 0. ,   
        #    'left_hip_roll_joint' : 0,               
        #    'left_hip_pitch_joint' : -0.1,#-0.1,         
        #    'left_knee_joint' : 0.3, #0.3,       
        #    'left_ankle_pitch_joint' : -0.2,#-0.2,     
        #    'left_ankle_roll_joint' : 0,
        #    'left_wrist_roll_joint' : 0,
        #    'left_wrist_pitch_joint': 0.0,
        #     'left_wrist_yaw_joint': 0.0,         
        #    'right_hip_yaw_joint' : 0., 
        #    'right_hip_roll_joint' : 0, 
        #    'right_hip_pitch_joint' : -0.1, #-0.1,                                       
        #    'right_knee_joint' : 0.3, #0.3,                                             
        #    'right_ankle_pitch_joint': -0.2,#-0.2,                              
        #    'right_ankle_roll_joint' : 0,     
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
        #     'waist_yaw_joint' : 0.0, 
        #     'waist_pitch_joint' : 0.0, 
        #     'waist_roll_joint' : 0.0, 
        #     'left_shoulder_pitch_joint' : 0.0,
        #     'left_shoulder_roll_joint' : 0.3, 
        #     'left_shoulder_yaw_joint' : 0.0,
        #     'left_elbow_joint' : 0,
        #     'right_shoulder_pitch_joint' : 0,
        #     'right_shoulder_roll_joint' : -0.3,
        #     'right_shoulder_yaw_joint' : 0.0,
        #     'right_elbow_joint' : 0,
        # }

        # default_joint_angles = { 
        #    'left_hip_yaw_joint' : 0. ,   
        #    'left_hip_roll_joint' : 0,               
        #    'left_hip_pitch_joint' : -0.1,       
        #    'left_knee_joint' : 0.3,  
        #    'left_ankle_pitch_joint' : -0.2,    
        #    'left_ankle_roll_joint' : 0,     
        #     'left_wrist_roll_joint' : 0,
        #     'left_wrist_pitch_joint': 0.0,
        #     'left_wrist_yaw_joint': 0.0,    
        #    'right_hip_yaw_joint' : 0., 
        #    'right_hip_roll_joint' : 0, 
        #    'right_hip_pitch_joint' : -0.1,                                      
        #    'right_knee_joint' : 0.3,                                            
        #    'right_ankle_pitch_joint': -0.2,                            
        #    'right_ankle_roll_joint' : 0,       
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
        #     'waist_yaw_joint' : 0.0, 
        #     'waist_pitch_joint' : 0.0, 
        #     'waist_roll_joint' : 0.0, 
        #     'left_shoulder_pitch_joint' : 0,
        #     'left_shoulder_roll_joint' : 0.0,
        #     'left_shoulder_yaw_joint' : 0.0,
        #     'left_elbow_joint' : 0.8,
        #     'right_shoulder_pitch_joint' : 0,
        #     'right_shoulder_roll_joint' : 0.0,
        #     'right_shoulder_yaw_joint' : 0.0,
        #     'right_elbow_joint' : 0.8,
        # }


        ################### right leg standing pose ##############
        # target_joint_angles = { # = target angles [rad] when action = 0.0
        #    'left_hip_yaw_joint' : -0.0,   
        #    'left_hip_roll_joint' : 0.0,               
        #    'left_hip_pitch_joint' : -1,#-0.1,         
        #    'left_knee_joint' : 1, #0.3,       
        #    'left_ankle_pitch_joint' : 0,#-0.2,     
        #    'left_ankle_roll_joint' : 0,
        #    'left_wrist_roll_joint' : 0, 
        #    'left_wrist_pitch_joint': 0.0,
        #     'left_wrist_yaw_joint': 0.0,        
        #    'right_hip_yaw_joint' : -0.2, 
        #    'right_hip_roll_joint' : 0, 
        #    'right_hip_pitch_joint' : 0, #-0.1,                                       
        #    'right_knee_joint' : 0, #0.3,                                             
        #    'right_ankle_pitch_joint': 0,#-0.2,                              
        #    'right_ankle_roll_joint' : 0,     
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
        #     'waist_yaw_joint' : 0.0, 
        #     'waist_pitch_joint' : 0.0, 
        #     'waist_roll_joint' : 0.0, 
        #     'left_shoulder_pitch_joint' : 0.0,
        #     'left_shoulder_roll_joint' : 0.2, 
        #     'left_shoulder_yaw_joint' : 0.0,
        #     'left_elbow_joint' : 1.4,
        #     'right_shoulder_pitch_joint' : 0,
        #     'right_shoulder_roll_joint' : -0.2,
        #     'right_shoulder_yaw_joint' : 0.0,
        #     'right_elbow_joint' : 1.3,
        # }

        # right leg standing pose
        # default_joint_angles = { # = target angles [rad] when action = 0.0
        #    'left_hip_yaw_joint' : -0.0,   
        #    'left_hip_roll_joint' : 0.0,               
        #    'left_hip_pitch_joint' : -0.9,#-0.1,         
        #    'left_knee_joint' : 1, #0.3,       
        #    'left_ankle_pitch_joint' : -0.15,#-0.2,     
        #    'left_ankle_roll_joint' : 0,
        #    'left_wrist_roll_joint' : 0,
        #    'left_wrist_pitch_joint': 0.0,
        #     'left_wrist_yaw_joint': 0.0,         
        #    'right_hip_yaw_joint' : -0.2, 
        #    'right_hip_roll_joint' : 0, 
        #    'right_hip_pitch_joint' : 0, #-0.1,                                       
        #    'right_knee_joint' : 0, #0.3,                                             
        #    'right_ankle_pitch_joint': 0,#-0.2,                              
        #    'right_ankle_roll_joint' : 0,     
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
        #     'waist_yaw_joint' : 0.0, 
        #     'waist_pitch_joint' : 0.0, 
        #     'waist_roll_joint' : 0.0, 
        #     'left_shoulder_pitch_joint' : 0.0,
        #     'left_shoulder_roll_joint' : 0.2, 
        #     'left_shoulder_yaw_joint' : 0.0,
        #     'left_elbow_joint' : 1.4,
        #     'right_shoulder_pitch_joint' : 0,        breakpoint()
        #     'right_shoulder_roll_joint' : -0.2,
        #     'right_shoulder_yaw_joint' : 0.0,
        #     'right_elbow_joint' : 1.3,
        # }

        # ############ left leg standing pose ################
        default_joint_angles = [
            { # task 1, push
           'left_hip_yaw_joint' : -0.0,   
           'left_hip_roll_joint' : 0.0,               
           'left_hip_pitch_joint' : -0,#-0.1,         
           'left_knee_joint' : 0.5, #0.3, 0      
           'left_ankle_pitch_joint' : -0.5,#-0.2,     
           'left_ankle_roll_joint' : 0,
        #    'left_wrist_roll_joint' : 0,
        #    'left_wrist_pitch_joint': 0.0,
        #     'left_wrist_yaw_joint': 0.0,         
           'right_hip_yaw_joint' : -0.0, 
           'right_hip_roll_joint' : -0., 
           'right_hip_pitch_joint' : -0.9, #-0.1,                                       
           'right_knee_joint' : 1, #0.3,                                             
           'right_ankle_pitch_joint': -0.15,#-0.2,                              
           'right_ankle_roll_joint' : 0,     
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
            'waist_yaw_joint' : 0.0, 
            'waist_pitch_joint' : 0.0, 
            'waist_roll_joint' : 0.0, 
            'left_shoulder_pitch_joint' : 0.0,
            'left_shoulder_roll_joint' : 0.2, 
            'left_shoulder_yaw_joint' : 0.0,
            'left_elbow_joint' : 1.2,
            'right_shoulder_pitch_joint' : 0,
            'right_shoulder_roll_joint' : -0.2,
            'right_shoulder_yaw_joint' : 0.0,
            'right_elbow_joint' : 1.2,
        },
            { # task 2, mount
            # = target angles [rad] when action = 0.0
           'left_hip_yaw_joint' : -0.0,   
           'left_hip_roll_joint' : 0.0,               
           'left_hip_pitch_joint' : -0,#-0.1,         
           'left_knee_joint' : 0.5, #0.3, 0      
           'left_ankle_pitch_joint' : -0.5,#-0.2,     
           'left_ankle_roll_joint' : 0,
        #    'left_wrist_roll_joint' : 0,
        #    'left_wrist_pitch_joint': 0.0,
        #     'left_wrist_yaw_joint': 0.0,         
           'right_hip_yaw_joint' : -0.0, 
           'right_hip_roll_joint' : -0., 
           'right_hip_pitch_joint' : -0.9, #-0.1,                                       
           'right_knee_joint' : 1, #0.3,                                             
           'right_ankle_pitch_joint': -0.15,#-0.2,                              
           'right_ankle_roll_joint' : 0,     
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
            'waist_yaw_joint' : 0.0, 
            'waist_pitch_joint' : 0.0, 
            'waist_roll_joint' : 0.0, 
            'left_shoulder_pitch_joint' : 0.0,
            'left_shoulder_roll_joint' : 0.2, 
            'left_shoulder_yaw_joint' : 0.0,
            'left_elbow_joint' : 1.2,
            'right_shoulder_pitch_joint' : 0,
            'right_shoulder_roll_joint' : -0.2,
            'right_shoulder_yaw_joint' : 0.0,
            'right_elbow_joint' : 1.2,
        }]

        target_joint_angles = [
            { 
           'left_hip_yaw_joint' : 0. ,   
           'left_hip_roll_joint' : 0,               
           'left_hip_pitch_joint' : -0.1,       
           'left_knee_joint' : 0.3,  
           'left_ankle_pitch_joint' : -0.2,    
           'left_ankle_roll_joint' : 0,     
            # 'left_wrist_roll_joint' : 0,
            # 'left_wrist_pitch_joint': 0.0,
            # 'left_wrist_yaw_joint': 0.0,    
           'right_hip_yaw_joint' : 0., 
           'right_hip_roll_joint' : 0, 
           'right_hip_pitch_joint' : -0.1,                                      
           'right_knee_joint' : 0.3,                                            
           'right_ankle_pitch_joint': -0.2,                            
           'right_ankle_roll_joint' : 0,       
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
            'waist_yaw_joint' : 0.0, 
            'waist_pitch_joint' : 0.0, 
            'waist_roll_joint' : 0.0, 
            'left_shoulder_pitch_joint' : 0,
            'left_shoulder_roll_joint' : 0.0,
            'left_shoulder_yaw_joint' : 0.0,
            'left_elbow_joint' : 0.8,
            'right_shoulder_pitch_joint' : 0,
            'right_shoulder_roll_joint' : 0.0,
            'right_shoulder_yaw_joint' : 0.0,
            'right_elbow_joint' : 0.8,
        },
        { # = target angles [rad] when action = 0.0
           'left_hip_yaw_joint' : -0.0,   
           'left_hip_roll_joint' : 0.0,               
           'left_hip_pitch_joint' : -0,#-0.1,         
           'left_knee_joint' : 0, #0.3,       
           'left_ankle_pitch_joint' : -0,#-0.2,     
           'left_ankle_roll_joint' : 0,
        #    'left_wrist_roll_joint' : 0,
        #    'left_wrist_pitch_joint': 0.0,
        #     'left_wrist_yaw_joint': 0.0,         
           'right_hip_yaw_joint' : -0.0, 
           'right_hip_roll_joint' : 0, 
           'right_hip_pitch_joint' : -0.9, #-0.1,                                       
           'right_knee_joint' : 1, #0.3,                                             
           'right_ankle_pitch_joint': -0.15,#-0.2,                              
           'right_ankle_roll_joint' : 0,     
        #    'right_wrist_roll_joint' : 0,
        #    'right_wrist_pitch_joint': 0.0,
        #     'right_wrist_yaw_joint': 0.0,
            'waist_yaw_joint' : 0.0, 
            'waist_pitch_joint' : 0.0, 
            'waist_roll_joint' : 0.0, 
            'left_shoulder_pitch_joint' : 0.0,
            'left_shoulder_roll_joint' : 0.2, 
            'left_shoulder_yaw_joint' : 0.0,
            'left_elbow_joint' : 1.2,
            'right_shoulder_pitch_joint' : 0,
            'right_shoulder_roll_joint' : -0.2,
            'right_shoulder_yaw_joint' : 0.0,
            'right_elbow_joint' : 1.2,
        }]


        lin_vel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]  # x,y,z [m/s]
        ang_vel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]  # x,y,z [rad/s]

        obj_pos = [[0.1, -0.1, 0.13], [0.1, -0.1, 0.13]] # x,y,z [m] y 0.3
        # obj_pos = [0.0, 0, 0.15] # x,y,z [m]
        obj_rot = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]] # x,y,z,w [quat]
        obj_lin_vel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]  # x,y,z [m/s]
        obj_ang_vel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]  # x,y,z [rad/s]

        rsi_prob = .0 # probability of reference state initialization

    class env(LeggedRobotCfg.env):
        num_envs = 5120
        task_probs = [0.7, 0.3] # task 1: push, task 2: mount

        num_one_step_observations= 75+2+1+2 # ang_vel (3) + projected gravity (3) + dof pos (23) + dof vel (23) + action (23) + phase(2) +heading + hot_key
        num_one_step_privileged_observations = 75+3+2+1+2+4+12 # ang_vel (3) + projected gravity (3) + dof pos (23) + dof vel (23) + action (23) + lin_vel (3) + phase(2) + heading + hot_key + contact_label(4) + obj_state (12)
        num_actions = 23
        num_dofs = 23 + 4 
        num_history_length = 10
        num_vae_latent = 32 # 64
        num_actor_observations = num_one_step_observations + num_vae_latent + 3
        num_observations = num_history_length * num_one_step_observations
        num_privileged_obs = num_history_length * num_one_step_privileged_observations
        num_recons_observations = 79
        episode_length_s = 10 # episode length in seconds
        unactuated_timesteps = 0#30

        include_history_steps = None

        num_amp_history_steps = 2  #10
        amp_motion_files = MOTION_FILES
        num_amp_observations = 61
        obs_amp_type = 2 # todo: 0 1是hemera，2是g1，3.3日改成2还有bug

        amp_num_preload_transitions = 2000000

    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'hip': 150,
                     'knee': 200,
                     'ankle': 40,
                     'shoulder': 100,
                     'elbow': 100,
                     'waist': 100,
                     'wrist': 100,
                     }  # [N*m/rad]
        damping = {  'hip': 4,
                     'knee': 6,
                     'ankle': 2,
                     'shoulder': 4,
                     'elbow': 4,
                     'waist': 4,
                     'wrist': 4,
                     }  # [N*m/rad]  # [N*m*s/rad]
        # action scale: target angle = actionRescale * action + cur_dof_pos
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class terrain:
        mesh_type = 'plane' # "heightfield" # none, plane, heightfield or trimesh
        horizontal_scale = 0.1 # [m]
        vertical_scale = 0.005 # [m]
        border_size = 25 # [m]
        curriculum = True
        static_friction = 0.8
        dynamic_friction = 0.7
        restitution = 0.3
        # rough terrain only:
        measure_heights = False
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False # select a unique terrain type and pass all arguments
        terrain_kwargs = None # Dict of arguments for selected terrain
        max_init_terrain_level = 5 # starting curriculum state
        terrain_length = 8.
        terrain_width = 8.
        num_rows = 1 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        terrain_proportions = [1, 0., 0, 0, 0]
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/g1/g1_23dof_lock_wrist.urdf'
        name = "g1"
        # left_foot_name = "left_ankle_pitch"     ## mistake by host ????????
        # right_foot_name = "right_ankle_pitch"
        left_foot_name = "left_ankle_roll"
        right_foot_name = "right_ankle_roll"
        left_knee_name = 'left_knee'
        right_knee_name = 'right_knee'
        foot_name = "ankle_roll"
        penalize_contacts_on = ["elbow", 'shoulder', 'waist', 'knee', 'hip']
        terminate_after_contacts_on = []    #'torse'

        left_shoulder_name = "left_shoulder"
        right_shoulder_name = "right_shoulder"

        left_leg_joints = ['left_hip_yaw_joint', 'left_hip_roll_joint', 'left_hip_pitch_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint']
        right_leg_joints = ['right_hip_yaw_joint', 'right_hip_roll_joint', 'right_hip_pitch_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint']
        left_hip_joints = ['left_hip_yaw_joint']
        right_hip_joints = ['right_hip_yaw_joint']
        left_hip_roll_joints = ['left_hip_roll_joint']
        right_hip_roll_joints = ['right_hip_roll_joint']    
        left_hip_pitch_joints = ['left_hip_pitch_joint']
        right_hip_pitch_joints = ['right_hip_pitch_joint']    

        left_shoulder_roll_joints = ['left_shoulder_roll_joint']
        right_shoulder_roll_joints = ['right_shoulder_roll_joint']    

        left_knee_joints = ['left_knee_joint']
        right_knee_joints = ['right_knee_joint']    

        left_arm_joints = ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint'] # , 'left_wrist_roll_joint'
        right_arm_joints = ['right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint'] # , 'right_wrist_roll_joint'
        waist_joints = ["waist_yaw_joint", 'waist_roll_joint', 'waist_pitch_joint']
        knee_joints = ['left_knee_joint', 'right_knee_joint']
        ankle_joints = [ 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint']

        keyframe_name = "keyframe"
        head_name = 'keyframe_head'

        trunk_names = ["pelvis", "torso"]
        base_name = 'torso_link'

        left_upper_body_names = ['left_shoulder_pitch', 'left_elbow']
        right_upper_body_names = ['right_shoulder_pitch', 'right_elbow']
        left_lower_body_names = ['left_hip_pitch', 'left_ankle_roll', 'left_knee']
        right_lower_body_names = ['right_hip_pitch', 'right_ankle_roll', 'right_knee']

        left_ankle_names = ['left_ankle_roll']
        right_ankle_names = ['right_ankle_roll']

        left_toe_names = ['auxiliary_left_toe_link']
        right_toe_names = ['auxiliary_right_toe_link']

        left_heel_names = ['auxiliary_left_heel_link']
        right_heel_names = ['auxiliary_right_heel_link']

        key_body_name = ["ankle_roll", "waist"] # , "wrist_yaw"

        # g1_joints = ['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 
        #            'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 
        #            'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 'left_shoulder_pitch_joint', 
        #            'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'right_shoulder_pitch_joint', 
        #            'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint']  # 25dof

        # g1_joints = ['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 
        #              'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 
        #              'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 
        #              'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 
        #              'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']  # 29dof
        
        g1_joints = ['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 
                'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 
                'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 
                'left_elbow_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 
                'right_shoulder_yaw_joint', 'right_elbow_joint']  # 23dof (lock wrist)

        
        obj_name = 'skateboard'
        # obj_file = '{LEGGED_GYM_ROOT_DIR}/resources/skateboard/skateboard.urdf'
        # obj_base_name = ['dummy_link']
        # obj_joints = ['L1_J', 'L2_J', 'R1_J','R2_J']
        obj_file = '{LEGGED_GYM_ROOT_DIR}/resources/skateboard/skateboard_simplified.urdf'
        obj_base_name = ['board_deck']
        obj_joints = ['front_left_wheel', 'front_right_wheel', 'rear_left_wheel', 'rear_right_wheel']

        density = 0.001
        angular_damping = 0.01
        linear_damping = 0.01
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.01
        thickness = 0.01
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = False

    class rewards( LeggedRobotCfg.rewards ):
        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 0.9
        base_height_target = 0.8
        only_positive_rewards = False # if true negative total rewards are clipped at zero (avoids early termination problems)
        orientation_sigma = 1
        is_gaussian = True
        target_head_height = 1.2
        target_head_margin = 0.3
        target_left_foot_height = 0.2
        target_left_foot_margin = 0.08
        target_right_foot_height = 0.2
        target_right_foot_margin = 0.08
        smallest_board_contact_force = 30
        # *_phase used to define whether the robot is standing up or not (boolean indicator for the reward)
        target_base_height_phase1 = 0.65
        target_base_height_phase2 = 0.65
        target_base_height_phase3 = 0.65
        orientation_threshold = 0.9 # 0.99
        left_foot_displacement_sigma = -2
        right_foot_displacement_sigma = -2
        target_dof_pos_sigma = -1
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)

        stance_ratio = 0.2  # stance time / whole period
        phase_freq = 0.833 # 1/period
        foot_force_sigma = 0.1
        foot_vel_sigma = 0.005

        min_glide_vel = 1.0
        max_glide_vel = 2.0

        reward_groups = ['task', 'regu', 'disc']#'style', 'target'] #   'disc' for amp discriminator
        num_reward_groups = len(reward_groups)
        reward_group_weights = [2., 0.1, 3.] #, 1]

        num_compute_average_epl = 10000 # moving average

        class scales:
            # task_orientation = 1
            task_head_height = 1
            task_board_stand = 1
            task_orientation_alignment = 1
            task_board_glide = 1
            task_periodic_gait = 1

    class constraints( LeggedRobotCfg.rewards ):
        is_gaussian = True
        # target_head_height = 1.2
        # target_head_margin = 1
        # orientation_height_threshold = 0.9
        # target_base_height = 0.45

        left_foot_displacement_sigma = -2
        right_foot_displacement_sigma = -2
        hip_yaw_var_sigma = -2
        target_dof_pos_sigma = -0.1
        post_task = False
        
        class scales:
            # regularization reward
            regu_dof_acc = -2.5e-7
            regu_action_rate = -0.01
            regu_smoothness = -0.01 
            regu_torques = -2.5e-6
            regu_joint_power = -2.5e-5
            regu_dof_vel = -1e-3
            regu_joint_tracking_error = -0.00025
            regu_dof_pos_limits = -100.0
            regu_dof_vel_limits = -1 

            # # style reward
            # style_waist_deviation = -10
            # style_hip_yaw_deviation = -10
            # style_hip_roll_deviation = -10
            # style_shoulder_roll_deviation = -2.5
            # style_left_foot_displacement = 2.5
            # style_right_foot_displacement = 2.5
            # style_knee_deviation = -0.25
            # style_shank_orientation = 0 #10
            # style_ground_parallel = 0 #20
            # style_feet_distance = 0 #-10
            # style_style_ang_vel_xy = 1

            # # post-task reward
            # target_ang_vel_xy = 10
            # # target_ang_vel_z = 10
            # target_lin_vel_xy = 10
            # target_feet_height_var = 0 #2.5
            # target_target_upper_dof_pos = 10
            # # target_target_lower_dof_pos = 10 #15
            # target_target_orientation = 10
            # target_target_base_height = 10

    class domain_rand:
        use_random = True

        randomize_actuation_offset = use_random
        actuation_offset_range = [-0.05, 0.05]

        randomize_motor_strength = use_random
        motor_strength_range = [0.9, 1.1]

        randomize_payload_mass = use_random
        payload_mass_range = [-2, 5]

        randomize_com_displacement = use_random
        com_displacement_range = [-0.03, 0.03]

        randomize_link_mass = use_random
        link_mass_range = [0.8, 1.2]
        
        randomize_friction = use_random
        friction_range = [0.9, 1] # [0.1, 1]
        
        randomize_restitution = use_random
        restitution_range = [0.0, 1.0]
        
        randomize_kp = use_random
        kp_range = [0.85, 1.15]
        
        randomize_kd = use_random
        kd_range = [0.85, 1.15]
        
        randomize_initial_joint_pos = True
        # initial_joint_pos_scale = [0.9, 1.1]
        # initial_joint_pos_offset = [-0.1, 0.1]
        initial_joint_pos_scale = [1, 1.]
        initial_joint_pos_offset = [-0.05, 0.05]
        
        push_robots = False
        push_interval_s = 3
        max_push_vel_xy = 0.5

        delay = use_random
        max_delay_timesteps = 5
    
    class curriculum:
        pull_force = False
        force = 0 # 100*2=200 is the actuatl force because of a extra keyframe torso link
        dof_vel_limit = 300
        base_vel_limit = 20
        threshold_height = 0.9
        no_orientation = False

    class sim:
        dt =  0.005
        substeps = 1
        gravity = [0., 0. ,-9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 8
            num_velocity_iterations = 1
            contact_offset = 0.01  # [m]
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.5 #0.5 [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**24 #2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = 2 # 0: never, 1: last sub-step, 2: all sub-steps (default=2)
            # gpu_found_lost_aggregate_pairs_capacity = 1000 * 1024 * 1024


class G1CfgPPO( LeggedRobotCfgPPO ):
    runner_class_name = 'AMPVAEOnPolicyRunner'
    class policy:
        init_noise_std = 0.8
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256]
        vae_encoder_hidden_dims=[256, 128, 64]
        vae_decoder_hidden_dims=[64, 128]
        vae_latent_dims = 32
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
        # smoothness
        value_smoothness_coef = 0.1
        smoothness_upper_bound = 1.0
        smoothness_lower_bound = 0.1

        recons_obs_weight = [1.0]
    
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        save_interval = 1000 # check for potential saves every this many iterations
        experiment_name = 'g1_amp_vae_multi_task'
        policy_class_name = 'ActorCriticVAE'
        algorithm_class_name = 'AMPVAEPPO'
        init_at_random_ep_len = True
        max_iterations = 20000 # number of policy updates

        amp_reward_coef = 2.0
        amp_motion_files = MOTION_FILES
        amp_num_preload_transitions = 2000000
        amp_task_reward_lerp = 1.0
        amp_style_reward_lerp = 0.0 # 如果是1的话，就没有task,只有style
        amp_discr_hidden_dims = [1024, 512]

        # min_normalized_std = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, \
        #                 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, \
        #                 0.05, 0.05, 0.05, \
        #                 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, \
        #                 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]
        min_normalized_std = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, \
                        0.05, 0.05, 0.05, 0.05, 0.05, 0.05, \
                        0.05, 0.05, 0.05, \
                        0.02, 0.02, 0.02, 0.02, \
                        0.02, 0.02, 0.02, 0.02]