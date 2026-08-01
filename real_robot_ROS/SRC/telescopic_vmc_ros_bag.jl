# =======================================================================================
# ROS2 TELESCOPIC VMC NODE
# =======================================================================================
# This script implements a Virtual Mechanism Control (VMC) node for a robotic arm using ROS2.
# It generates a virtual "telescopic chain" topology that adapts to obstacles and guides the robot.

println("[BOOT] Starting Julia script...")

# Imports
using PythonCall
using GeometryBasics: Vec3f, Point3f
using LinearAlgebra
using MeshIO
using StaticArrays
using VMRobotControl
using VMRobotControl: robot_ndof
using DifferentialEquations
using FileIO, UUIDs
using Base.Threads
using Printf

println("[BOOT] Libraries loaded.")

# --- Format Configuration ---
# Register DAE format for mesh loading if not already present.
try
    FileIO.add_format(format"DAE", (), ".dae", [:DigitalAssetExchangeFormatIO => UUID("43182933-f65b-495a-9e05-4d939cea427d")])
catch
end

# ============================================================================
# === 1. GLOBAL PARAMETERS ===
# ============================================================================

println("[BOOT] Importing ROS2 Python modules...")
# Import ROS2 and message types via PythonCall
const rclpy = pyimport("rclpy")
const Node = pyimport("rclpy.node").Node
const std_msgs = pyimport("std_msgs.msg")
const sensor_msgs = pyimport("sensor_msgs.msg")
const geometry_msgs = pyimport("geometry_msgs.msg")
const visualization_msgs = pyimport("visualization_msgs.msg") 
println("[BOOT] Python modules imported.")

# Generation and Physics Parameters 
const MAX_SEGMENTS = 10                # Maximum number of segments in the virtual chain
const L_SEGMENT_DEFAULT = 0.15         # Default length of each segment
const ARRIVAL_THRESHOLD =L_SEGMENT_DEFAULT # Distance threshold to stop generation

# VMC Stiffness and Damping
const K_TELESCOPIC = 80.0              # Stiffness for telescopic joints
const D_TELESCOPIC = 5.0               # Damping for telescopic joints
const K_ATTR_GEN = 80.0                # Attraction stiffness for generation phase
const K_REPEL_OBS = -70.0              # Repulsion stiffness from obstacles (negative for repulsion)
const W_REPEL_OBS = 0.1                # Width of the Gaussian repulsion field


# Segment Inertia Properties
const SEG_MASS = 1.0
const SEG_INERTIA_VAL = (1/12) * SEG_MASS * L_SEGMENT_DEFAULT^2
# Diagonal inertia tensor for segments
const SEG_INERTIA_TENSOR = SMatrix{3,3}(SEG_INERTIA_VAL, 0, 0, 0, SEG_INERTIA_VAL, 0, 0, 0, 1e-3)

# Robot Tracking Parameters
const GRIP_BAR_LENGTH_HALF = 0.20      # Half-length of the virtual grip bar
const GRIP_TRIANGLE_HEIGHT = 0.20      # Height of the virtual grip triangle

const MAX_OBSTACLES = 15                # Max supported obstacles
const OBSTACLE_CEMETERY = SVector(0.0, 0.0, -5.0) # Default position for unused obstacles

# Expected joint names for the robot
const DESIRED_JOINT_ORDER = ["fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4", "fr3_joint5", "fr3_joint6", "fr3_joint7"]

# ============================================================================
# === 2. DATA STRUCTURES & SHARED STATE ===
# ============================================================================

# --- STRUTTURA PER IL MONITORAGGIO ---
struct ForceMonitor
        ids::Vector{Any}          
        names::Vector{String}
end

# Mutable struct to hold the ROS node state, thread-safe with a lock.
mutable struct RosState
    lock::ReentrantLock
    
    # Vision Data
    target_pose::Union{Nothing, SVector{3, Float64}} # Target position from vision
    obstacle_poses::Vector{SVector{3, Float64}}      # Obstacle positions
    vision_received::Bool                            # Flag: target received

    # Robot Data
    q_robot::Vector{Float64}                         # Current joint positions
    dq_robot::Vector{Float64}                        # Current joint velocities
    robot_received::Bool                             # Flag: robot state received
    
    # Sync Flags
    obstacles_received::Bool                         # Flag: obstacles received

    # VMC References (updated in callbacks)
    pivot_ref::Union{Nothing, Ref{Transform{Float64}}}      # Reference for the base pivot
    obstacle_refs::Vector{Ref{SVector{3, Float64}}}         # References for obstacle positions
    slider_pos_ref::Union{Nothing, Ref{SVector{3, Float64}}}# Reference for the slider (robot target on chain)
    p1_ref::Union{Nothing, Ref{SVector{3, Float64}}}        # Ref for grip point 1
    p2_ref::Union{Nothing, Ref{SVector{3, Float64}}}        # Ref for grip point 2
    p3_ref::Union{Nothing, Ref{SVector{3, Float64}}}        # Ref for grip point 3
    rob_prog_ref::Union{Nothing, Ref{SVector{1, Float64}}}  # Reference for robot progress along chain
    
    RosState() = new(
        ReentrantLock(),
        nothing,
        [OBSTACLE_CEMETERY for _ in 1:MAX_OBSTACLES],
        false,
        zeros(7),
        zeros(7),
        false,
        false,
        nothing,
        Ref{SVector{3, Float64}}[],
        nothing,
        nothing,
        nothing,
        nothing,
        nothing
    )
end

# Struct to pass static configuration and IDs to the control callback.
struct ControlArgs
    state::RosState
    gen_lens::Vector{Float64}
    num_segs::Int
    bar_total_len::Float64
    slider_id::Any
    pivot_id::Any
    tcp_id::Any
    seg_ids::Vector{Any}
end




# ============================================================================
# === 3. VISUALIZATION HELPER (OFFLOADED) ===
# ============================================================================
# Publishes raw chain coordinates to a ROS topic for external visualization.
# This offloads the heavy visualization work to a separate Python node.
# Publishes raw chain coordinates to a ROS topic for external visualization.
# NOW INCLUDES TIMESTAMP [sec, nsec, x1, y1, z1, x2, y2, z2...]
function publish_raw_chain_data(pub, cache, args::ControlArgs, node)
    # 1. Get ROS Time
    ros_now = node.get_clock().now()
    time_tuple = ros_now.seconds_nanoseconds()
    t_sec = pyconvert(Float64, time_tuple[0])
    t_nsec = pyconvert(Float64, time_tuple[1])

    raw_data = Float64[]
    
    # 2. Push Timestamp first (Indices 0 and 1)
    push!(raw_data, t_sec, t_nsec)

    # 3. Get current pivot position
    p_piv = configuration(cache, args.pivot_id)
    push!(raw_data, p_piv[1], p_piv[2], p_piv[3])
    
    # 4. Get positions of all segments
    for seg_id in args.seg_ids
        p_s = configuration(cache, seg_id)
        push!(raw_data, p_s[1], p_s[2], p_s[3])
    end
    
    msg = std_msgs.Float64MultiArray()
    msg.data = pylist(raw_data) 
    pub.publish(msg)
end

# ============================================================================
# === 4. ROS CALLBACKS ===
# ============================================================================

# Callback for robot joint states. Updates q_robot and dq_robot.
function joint_state_callback(msg, state::RosState)
    try
        names = pyconvert(Vector{String}, msg.name)
        positions = pyconvert(Vector{Float64}, msg.position)
        velocities = pyconvert(Vector{Float64}, msg.velocity)
        
        pos_map = Dict(zip(names, positions))
        vel_map = Dict(zip(names, velocities))

        q_temp = Vector{Float64}(undef, 7)
        dq_temp = Vector{Float64}(undef, 7)

        found_all = true
        # Ensure we get data for all required joints in the correct order
        for (i, joint_name) in enumerate(DESIRED_JOINT_ORDER)
            if !haskey(pos_map, joint_name) 
                found_all = false
                break 
            end
            q_temp[i] = pos_map[joint_name]
            dq_temp[i] = vel_map[joint_name]
        end

        if found_all
            lock(state.lock) do
                state.q_robot = q_temp
                state.dq_robot = dq_temp
                if !state.robot_received
                    println("[CB-ROBOT] First robot packet received.")
                    state.robot_received = true
                end
            end
        end
    catch e
        println("[ERR-JOINT] ", e)
    end
end

# Callback for target pose. Updates target_pose and pivot reference.
function target_callback(msg, state::RosState)
    try
        x = pyconvert(Float64, msg.pose.position.x)
        y = pyconvert(Float64, msg.pose.position.y)
        z = pyconvert(Float64, msg.pose.position.z)
        target_rob = SVector(x, y, z)
        
        lock(state.lock) do
            state.target_pose = target_rob
            if !state.vision_received
                println("[CB-TARGET] Target received: $target_rob")
                state.vision_received = true
            end
            # Update pivot reference if VMC is running
            if !isnothing(state.pivot_ref)
                state.pivot_ref[] = Transform(target_rob)
            end
        end
    catch e
        println("[ERR-TARGET] ", e)
    end
end

# Callback for obstacles. Updates obstacle_poses and VMC references.
function obstacles_callback(msg, state::RosState)
    try
        markers = msg.markers
        num_markers = pyconvert(Int, length(markers))
        new_obs = [OBSTACLE_CEMETERY for _ in 1:MAX_OBSTACLES]
        
        count = 0
        for i in 0:(num_markers-1)
            if count >= MAX_OBSTACLES break end
            m = markers[i]
            # Leggi il namespace del marker
            ns_str = pyconvert(String, m.ns)
            
            # Se il namespace contiene "visual", è il cubo estetico -> IGNORALO
            if occursin("visual", ns_str)
                continue
            end
            x = pyconvert(Float64, m.pose.position.x)
            y = pyconvert(Float64, m.pose.position.y)
            z = pyconvert(Float64, m.pose.position.z)
            new_obs[count+1] = SVector(x, y, z)
            count += 1
        end
        
        lock(state.lock) do
            state.obstacle_poses = new_obs
            if !state.obstacles_received
                println("[CB-OBS] Obstacles received ($num_markers).")
                state.obstacles_received = true
            end
            
            # Update live VMC references
            if !isempty(state.obstacle_refs)
                limit = min(length(state.obstacle_refs), MAX_OBSTACLES)
                for k in 1:limit
                    state.obstacle_refs[k][] = new_obs[k]
                end
            end
        end
    catch e
        println("[ERR-OBS] ", e)
    end
end

# ============================================================================
# === 5. TOPOLOGY GENERATION LOGIC ===
# ============================================================================

# Generates the initial chain topology (segments) from target to robot start.
# It simulates a "growing" snake that avoids obstacles and reaches for the robot.
function generate_topology(initial_pivot_pos, initial_obstacle_pos, robot_start_pos)
    println("[GEN] === Starting Topology Generation ===")
    vm_gen = Mechanism{Float64}("SnakeGenerator")
    
    # Setup base pivot at target position
    gen_pivot = add_frame!(vm_gen, "gen_pivot")
    gen_ry = add_frame!(vm_gen, "gen_ry")
    add_joint!(vm_gen, Rigid(Transform(initial_pivot_pos)); parent=root_frame(vm_gen), child=gen_pivot, id="Gen_Pivot_Joint")
    add_joint!(vm_gen, Revolute(SVector(0., 0., 1.)); parent=gen_pivot, child=gen_ry, id="Gen_Base_Yaw")
    
    add_coordinate!(vm_gen, FrameOrigin(gen_pivot); id="gen_pivot")
    add_coordinate!(vm_gen, ConstCoord(robot_start_pos); id="Gen_Target")

    prev_frame = gen_ry
    q_prev = Float64[]
    gen_results_lengths = Float64[]
    gen_results_angles = Tuple{Float64, Float64}[]
    reached = false
    num_segs = 0

    # === NUOVO: Generazione Proxy Pavimento ===
    # Creiamo una serie di ostacoli virtuali sotto il pavimento lungo la linea ideale
    floor_proxies = SVector{3, Float64}[]
    dist_total = norm(robot_start_pos - initial_pivot_pos)
    num_proxies = ceil(Int, dist_total / 0.10) # Un proxy ogni 10cm
    
    for k in 0:num_proxies
        alpha = k / max(1, num_proxies)
        # Interpola linearmente tra pivot e robot
        pos_interp = (1-alpha)*initial_pivot_pos + alpha*robot_start_pos
        # Aggiungi il proxy a z = -0.2 (leggermente sotto terra)
        push!(floor_proxies, SVector(pos_interp[1], pos_interp[2], -0.2))
    end
    # ==========================================
    
    # Iteratively add segments until the robot start position is reached
    while !reached && num_segs < MAX_SEGMENTS
        num_segs += 1
        i = num_segs
        
        # Create frames for new segment
        joint_frame = add_frame!(vm_gen, "gen_j$(i)")
        s_frame = add_frame!(vm_gen, "gen_seg$(i)")
        parent_j = (i == 1) ? prev_frame : add_frame!(vm_gen, "gen_int$(i)")
        
        # Add joints (Yaw + Pitch)
        if i > 1
            add_joint!(vm_gen, Revolute(SVector(0., 0., 1.)); parent=prev_frame, child=parent_j, id="Gen_J$(i)_Yaw")
        end
        add_joint!(vm_gen, Revolute(SVector(1., 0., 0.)); parent=parent_j, child=joint_frame, id="Gen_J$(i)_Pitch")
        
        # Add Prismatic joint for telescopic length
        prism_id = "Gen_Prism$(i)"
        add_joint!(vm_gen, Prismatic(SVector(0.0, 0.0, 1.0)); parent=joint_frame, child=s_frame, id=prism_id)
        
        # Physics components for the segment (Mass, Damper, Spring)
        prism_coord_id = "Gen_Len_Phys_Coord$(i)"
        add_coordinate!(vm_gen, JointSubspace(prism_id); id=prism_coord_id)
        add_component!(vm_gen, LinearInerter(SEG_MASS, prism_coord_id); id="Gen_Len_Inertia$(i)")
        add_component!(vm_gen, LinearDamper(D_TELESCOPIC * 2.0, prism_coord_id); id="Gen_Len_Phys_Damp$(i)")
        
        # Spring to maintain nominal length
        add_coordinate!(vm_gen, ConstCoord(SVector(L_SEGMENT_DEFAULT)); id="Gen_Nominal_Len$(i)")
        add_coordinate!(vm_gen, CoordDifference(prism_coord_id, "Gen_Nominal_Len$(i)"); id="Gen_Len_Err$(i)")
        add_component!(vm_gen, LinearSpring(K_TELESCOPIC, "Gen_Len_Err$(i)"); id="Gen_Len_Spring$(i)")
        
        # Rotational inertia and damping
        add_coordinate!(vm_gen, FrameAngularVelocity(joint_frame); id="Gen_Vel$(i)")
        add_component!(vm_gen, Inertia(SEG_INERTIA_TENSOR, "Gen_Vel$(i)"); id="Gen_Inertia$(i)")
        add_component!(vm_gen, LinearDamper(0.1 * I(3), "Gen_Vel$(i)"); id="Gen_RotDamp$(i)")
        
        add_coordinate!(vm_gen, FrameOrigin(s_frame); id="Gen_Pos$(i)")
        
        # Add repulsion from obstacles
        for (k, obs_pos) in enumerate(initial_obstacle_pos)
	    # Se l'ostacolo è nel "cimitero" (sotto terra), ignoralo per risparmiare calcoli
            if obs_pos[3] < -4.0 
                continue 
            end
            obs_name = "Gen_Obs$(i)_$(k)"
            if !haskey(vm_gen.coordinates, obs_name)
                add_coordinate!(vm_gen, ConstCoord(obs_pos); id=obs_name)
            end
            add_coordinate!(vm_gen, CoordDifference("Gen_Pos$(i)", obs_name); id="Gen_RepelErr$(i)_$(k)")
            add_component!(vm_gen, GaussianSpring("Gen_RepelErr$(i)_$(k)"; stiffness=K_REPEL_OBS, width=W_REPEL_OBS); id="Gen_Repel$(i)_$(k)")
        end

        # === NUOVO: Repulsione Pavimento (Proxy) ===
        # Respinge il segmento dai punti sotto il pavimento
        for (k, floor_pos) in enumerate(floor_proxies)
            f_name = "Gen_FloorObs$(i)_$(k)"
            # Aggiungi coordinata costante se non esiste
            if !haskey(vm_gen.coordinates, f_name)
                add_coordinate!(vm_gen, ConstCoord(floor_pos); id=f_name)
            end
            
            # Calcola distanza
            add_coordinate!(vm_gen, CoordDifference("Gen_Pos$(i)", f_name); id="Gen_FloorErr$(i)_$(k)")
            
            # Molla Gaussiana:
            # stiffness negativo = repulsione
            # width = 0.2 significa che a z=0 (distanza 0.2 dal proxy) la forza è ancora significativa
            add_component!(vm_gen, GaussianSpring("Gen_FloorErr$(i)_$(k)"; stiffness=-50.0, width=0.20); id="Gen_FloorRepel$(i)_$(k)")
        end
        # ==========================================
        
        # Remove attraction from previous segment and add to current
        if i > 1 && haskey(vm_gen.components, "Gen_Attract$(i-1)")
            delete!(vm_gen.components, "Gen_Attract$(i-1)")
        end
        add_coordinate!(vm_gen, CoordDifference("Gen_Pos$(i)", "Gen_Target"); id="Gen_AttrErr$(i)")
        add_component!(vm_gen, LinearSpring(K_ATTR_GEN, "Gen_AttrErr$(i)"); id="Gen_Attract$(i)")
        
        prev_frame = s_frame
        
        # Compile and solve statics/dynamics for this step
        m_step = compile(vm_gen)
        local q_start
        if i == 1
            q_start = [0.0, 0.0, L_SEGMENT_DEFAULT]
        else
            q_start = [q_prev; 0.0; 0.0; L_SEGMENT_DEFAULT]
        end
        
        cache = new_dynamics_cache(m_step)
        prob = get_ode_problem(cache, VMRobotControl.DEFAULT_GRAVITY, q_start, zero_q̇(m_step), (0.0, 5.0))
        sol = solve(prob, Tsit5(); abstol=1e-3, reltol=1e-3)
        q_prev = sol.u[end][1:config_size(m_step)]
        
        # Check if we reached the robot start position
        k_check = new_kinematics_cache(m_step)
        kinematics!(k_check, 0.0, q_prev)
        tip_id_c = get_compiled_coordID(m_step, "Gen_Pos$(i)")
        current_tip_pos = configuration(k_check, tip_id_c)
        dist = norm(robot_start_pos - current_tip_pos)
        current_len = q_prev[end]
        
        if dist <= ARRIVAL_THRESHOLD && current_len <= (L_SEGMENT_DEFAULT * 1.3)
            reached = true
        end
    end
    
    println("[GEN] Topology completed with $num_segs segments.")
    
    # Extract final angles and lengths
    idx = 1
    push!(gen_results_angles, (q_prev[idx], q_prev[idx+1]))
    push!(gen_results_lengths, q_prev[idx+2])
    idx += 3
    for i in 2:num_segs
        push!(gen_results_angles, (q_prev[idx], q_prev[idx+1]))
        push!(gen_results_lengths, q_prev[idx+2])
        idx += 3
    end
    return num_segs, gen_results_lengths, gen_results_angles, q_prev
end

# ============================================================================
# === 6. CONTROL FUNCTION (CALLBACK) ===
# ============================================================================

# Runs at every control step. Updates the "slider" position on the chain based on robot position.
function my_control_callback(cache, t, args::ControlArgs, dt)
    # 1. Retrieve current positions of pivot, segments, and robot TCP
    p_pivot = configuration(cache, args.pivot_id)
    p_segs = [configuration(cache, sid) for sid in args.seg_ids]
    points_path = pushfirst!(copy(p_segs), p_pivot)
    p_robot = configuration(cache, args.tcp_id)
    
    # 2. Project Robot position onto the chain (find closest point "s_proj")
    best_dist = Inf
    s_proj = 0.0
    acc_s = 0.0
    
    for k in 1:(length(points_path)-1)
        p_s = points_path[k]
        p_e = points_path[k+1]
        v_seg = p_e - p_s
        len_sq = dot(v_seg, v_seg)
        real_len = sqrt(len_sq)
        
        if len_sq > 1e-6
            t_p = clamp(dot(p_robot - p_s, v_seg) / len_sq, 0.0, 1.0)
            cls = p_s + v_seg * t_p
            d_sq = dot(cls - p_robot, cls - p_robot)
            if d_sq < best_dist
                best_dist = d_sq
                s_proj = acc_s + t_p * real_len
            end
        end
        acc_s += real_len
    end
    
    # Update Robot Progress Reference (feedback for slider spring)
    args.state.rob_prog_ref[] = SVector(s_proj)
    
    # 3. Calculate Cartesian Target for the Slider (Visual/Physics Target)
    s_val = clamp(configuration(cache, args.slider_id)[1], 0.0, args.bar_total_len)
    
    curr_s = 0.0
    seg_idx = 1
    ratio = 0.0
    
    # Find which segment the slider is currently on
    for i in 1:args.num_segs
        li = args.gen_lens[i]
        if s_val <= (curr_s + li) || i == args.num_segs
            seg_idx = i
            ratio = clamp((s_val - curr_s)/li, 0.0, 1.0)
            break
        end
        curr_s += li
    end
    
    # Interpolate position
    p_s = points_path[seg_idx]
    p_e = points_path[seg_idx+1]
    pos_3d = p_s + (p_e - p_s)*ratio
    
    # Update references for the "Grip" triangle orientation
    AXIS_SIDE = SVector(1.,0.,0.); AXIS_UP = SVector(0.,-1.,0.)
    args.state.slider_pos_ref[] = pos_3d
    args.state.p1_ref[] = pos_3d + AXIS_SIDE*GRIP_BAR_LENGTH_HALF
    args.state.p2_ref[] = pos_3d - AXIS_SIDE*GRIP_BAR_LENGTH_HALF
    args.state.p3_ref[] = pos_3d + AXIS_UP*GRIP_TRIANGLE_HEIGHT
end

# ============================================================================
# === 7. MAIN LOOP ===
# ============================================================================

function main()
    println("[MAIN] Main Start.")
    
    try 
        # --- ROS2 Init ---
        println("[MAIN] Init ROS2 Context...")
        if !pyconvert(Bool, rclpy.ok())
            rclpy.init()
        else
            println("[MAIN] ROS2 context already active, skipping init.")
        end

        node = Node("julia_telescopic_vmc")
        println("[MAIN] Node created: julia_telescopic_vmc")
        
        state = RosState()
        println("[MAIN] ROS State initialized.")
        
        # --- Publisher/Subscriber Setup ---
        pub_torques = node.create_publisher(std_msgs.Float64MultiArray, "/NS_1/julia_torque_controller/external_torques", 10)




        pub_force_debug = node.create_publisher(std_msgs.Float64MultiArray, "/vmc/forces", 10) # NUOVO
        



        pub_chain_raw = node.create_publisher(std_msgs.Float64MultiArray, "/vmc/chain_raw_points", 10)

        node.create_subscription(sensor_msgs.JointState, "/NS_1/joint_states", msg -> joint_state_callback(msg, state), 10)
        node.create_subscription(geometry_msgs.PoseStamped, "/vision/target_pose", msg -> target_callback(msg, state), 10)
        node.create_subscription(visualization_msgs.MarkerArray, "/vmc/obstacles_debug", msg -> obstacles_callback(msg, state), 10)
        println("[MAIN] Pub/Sub created.")

        # --- Robot URDF Setup ---
        println("[MAIN] Robot URDF Setup...")
        module_path = joinpath(splitpath(splitdir(pathof(VMRobotControl))[1])[1:end-1])
        urdf_path = joinpath(module_path, "URDFs/franka_description/urdfs/fr3_franka_hand(copy).urdf")
        println("[MAIN] URDF Path: $urdf_path")
        
        cfg = URDFParserConfig(;suppress_warnings=true)
        robot = parseURDF(urdf_path, cfg)
        add_gravity_compensation!(robot, VMRobotControl.DEFAULT_GRAVITY)
        
        # Configure joint limits and dampers
        joint_limits = cfg.joint_limits
        for (i, τ_coulomb) in zip(1:7, [1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
            jname = "fr3_joint$i"
            cid = "J$i"
            add_coordinate!(robot, JointSubspace(jname); id=cid)
            limits = joint_limits[jname]
            if !isnothing(limits) && !isnothing(limits.lower) && !isnothing(limits.upper)
                add_deadzone_springs!(robot, 50.0, (limits.lower+0.1, limits.upper-0.1), cid)
            end
            add_component!(robot, TanhDamper(τ_coulomb, 1e-1, cid); id="JDamp$i")
        end
        
        # Define virtual frames on robot TCP for orientation control
        add_coordinate!(robot, FramePoint("fr3_hand_tcp", SVector(0.0, GRIP_BAR_LENGTH_HALF, 0.0)); id="P_grip_1")
        add_coordinate!(robot, FramePoint("fr3_hand_tcp", SVector(0.0, -GRIP_BAR_LENGTH_HALF, 0.0)); id="P_grip_2")
        add_coordinate!(robot, FramePoint("fr3_hand_tcp", SVector(GRIP_TRIANGLE_HEIGHT, 0.0, 0.0)); id="P_grip_3")
        add_coordinate!(robot, FrameOrigin("fr3_hand_tcp"); id="TCP")
        println("[MAIN] Robot URDF configured.")

        # --- Wait for Initial Data ---
        println("[MAIN] Waiting for initial data (Robot + Target Vision + Obstacles)...")
        t_start_loop = time()
        while pyconvert(Bool, rclpy.ok())
            rclpy.spin_once(node, timeout_sec=0.1)
            # Wait for robot, target AND obstacles
            if state.robot_received && state.vision_received && state.obstacles_received && !isnothing(state.target_pose)
                println("[MAIN] All data received! Proceeding with generation.")
                break
            end
            sleep(0.5)
        end
        
        # --- Phase 1: Generation ---
        state_snap = deepcopy(state)
        
        # Get current robot TCP position
        robot_temp = compile(robot)
        k_temp = new_kinematics_cache(robot_temp)
        q_full = zeros(config_size(robot_temp))
        q_full[1:7] = state_snap.q_robot
        kinematics!(k_temp, 0.0, q_full)
        tcp_id_t = get_compiled_coordID(robot_temp, "TCP")
        robot_start_pos = configuration(k_temp, tcp_id_t)
        
        println("[MAIN] Robot start position: $robot_start_pos")
        
        # Generate the chain topology
        num_segs, gen_lens, gen_angles, q_gen_final = generate_topology(state_snap.target_pose, state_snap.obstacle_poses, robot_start_pos)
        BAR_TOTAL_LEN = sum(gen_lens)
        
        # --- Phase 2: Final VMC Construction ---
        println("[MAIN] Final VMC Construction ($num_segs segments)...")
        vm = Mechanism{Float64}("RealSnake")
        
        # Setup Pivot attached to Target (can move if target moves)
        pivot_frame = add_frame!(vm, "pivot_frame")
        frame_rz = add_frame!(vm, "frame_rz")
        frame_ry = add_frame!(vm, "frame_ry")
        state.pivot_ref = Ref(Transform(state_snap.target_pose))
        add_joint!(vm, ReferenceJoint(state.pivot_ref); parent=root_frame(vm), child=pivot_frame, id="PivotAnchor")
        add_joint!(vm, Revolute(SVector(0., 0., 1.)); parent=pivot_frame, child=frame_rz, id="J_base_yaw")
        add_joint!(vm, Revolute(SVector(0., 1., 0.)); parent=frame_rz, child=frame_ry, id="J_base_pitch")
        add_coordinate!(vm, FrameOrigin(pivot_frame); id="Pivot_Pos")

        # Build the chain segments
        prev_fr = frame_ry
        for i in 1:num_segs
            j_fr = add_frame!(vm, "j$(i)_fr")
            s_fr = add_frame!(vm, "s$(i)_fr")
            if i == 1
                add_joint!(vm, Revolute(SVector(1., 0., 0.)); parent=prev_fr, child=j_fr, id="J_roll_base")
            else
                int_fr = add_frame!(vm, "int_fr_$(i)")
                add_joint!(vm, Revolute(SVector(0., 0., 1.)); parent=prev_fr, child=int_fr, id="J_seg$(i)_yaw")
                add_joint!(vm, Revolute(SVector(1., 0., 0.)); parent=int_fr, child=j_fr, id="J_seg$(i)_pitch")
            end
            
            # Telescopic joint
            add_joint!(vm, Prismatic(SVector(0., 0., 1.)); parent=j_fr, child=s_fr, id="J_seg$(i)_len")
            
            # Inertia and Damping
            add_coordinate!(vm, FrameAngularVelocity(s_fr); id="S$(i)_W")
            add_component!(vm, Inertia(SEG_INERTIA_TENSOR, "S$(i)_W"); id="S$(i)_I")
            add_component!(vm, LinearDamper(0.5 * I(3), "S$(i)_W"); id="S$(i)_D")
            
            # Linear Spring/Damper for length
            p_id = "Seg$(i)_Len_Q"
            add_coordinate!(vm, JointSubspace("J_seg$(i)_len"); id=p_id)
            add_component!(vm, LinearInerter(0.5, p_id); id="S$(i)_LI")
            add_component!(vm, LinearDamper(D_TELESCOPIC * 2.0, p_id); id="S$(i)_LD")
            add_coordinate!(vm, ConstCoord(SVector(L_SEGMENT_DEFAULT)); id="S$(i)_Nom")
            add_coordinate!(vm, CoordDifference(p_id, "S$(i)_Nom"); id="S$(i)_Err")
            add_component!(vm, LinearSpring(K_TELESCOPIC, "S$(i)_Err"); id="S$(i)_Spr")
            
            add_coordinate!(vm, FrameOrigin(s_fr); id="Seg$(i)_Pos")
            prev_fr = s_fr
        end

        # Slider Mechanism (Virtual point moving along the chain)
        slider_fr = add_frame!(vm, "slider_fr")
        add_joint!(vm, Prismatic(SVector(1.,0.,0.)); parent=root_frame(vm), child=slider_fr, id="J_slider")
        add_coordinate!(vm, JointSubspace("J_slider"); id="Slider_Q")
        add_component!(vm, LinearInerter(0.1, "Slider_Q"); id="Slider_I")
        
        # References for Slider and Orientation
        state.slider_pos_ref = Ref(robot_start_pos)
        state.p1_ref = Ref(robot_start_pos); state.p2_ref = Ref(robot_start_pos); state.p3_ref = Ref(robot_start_pos)
        add_coordinate!(vm, ReferenceCoord(state.slider_pos_ref); id="Slider_WPos")
        add_coordinate!(vm, ReferenceCoord(state.p1_ref); id="Ref_P1")
        add_coordinate!(vm, ReferenceCoord(state.p2_ref); id="Ref_P2")
        add_coordinate!(vm, ReferenceCoord(state.p3_ref); id="Ref_P3")

        # --- Phase 3: Complete System (VMS) ---
        # Combine Robot and Virtual Mechanism
        vms = VirtualMechanismSystem("System", robot, vm)
        
        # Setup Obstacle Repulsion for the Chain
        state.obstacle_refs = [Ref(OBSTACLE_CEMETERY) for _ in 1:MAX_OBSTACLES]
        for k in 1:MAX_OBSTACLES
            state.obstacle_refs[k][] = state_snap.obstacle_poses[k]
        end

        obs_ids = String[]
        for i in 1:MAX_OBSTACLES
            oid = "Obs_Ref_$(i)"
            push!(obs_ids, oid)
            add_coordinate!(vm, ReferenceCoord(state.obstacle_refs[i]); id=oid)
        end
        for i in 1:num_segs
            for (j, oid) in enumerate(obs_ids)
                add_coordinate!(vms, CoordDifference(".virtual_mechanism.Seg$(i)_Pos", ".virtual_mechanism.$oid"); id="S$(i)_O$(j)_E")
                add_component!(vms, GaussianSpring("S$(i)_O$(j)_E"; stiffness=K_REPEL_OBS, width=W_REPEL_OBS); id="S$(i)_O$(j)_S")
            end
        end

        # Setup Obstacle Repulsion for the Physical Robot
        # Definisci i punti extra come nella simulazione 4.5
        extra_points = Dict(
            "fr3_link4" => [SVector(-0.1, 0.20, 0.0), SVector(-0.1, 0.10, 0.0), SVector(-0.05, 0.05, 0.0), SVector(-0.1, 0.30, 0.0)],
        )

        robot_links = ["fr3_link3","fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7", "fr3_hand"]
        
        for lnk in robot_links
            # 1. Repulsione standard all'origine del link (già presente)
            lid = "$(lnk)_origin"
            if !haskey(coordinates(robot), lid) 
                add_coordinate!(robot, FrameOrigin(lnk); id=lid) 
            end
            
            # Ciclo sugli ID degli ostacoli ROS (Obs_Ref_1, Obs_Ref_2...)
            for (j, oid) in enumerate(obs_ids)
                add_coordinate!(vms, CoordDifference(".robot.$lid", ".virtual_mechanism.$oid"); id="R$(lnk)_O$(j)_Err")
                add_component!(vms, GaussianSpring("R$(lnk)_O$(j)_Err"; stiffness=-350.0, width=0.08); id="R$(lnk)_O$(j)_Spr")
            end

            # 2. Repulsione dai Punti Intermedi (PORTING DA 4.5)
            if haskey(extra_points, lnk)
                for (idx, pt_offset) in enumerate(extra_points[lnk])
                    pt_id = "$(lnk)_mid$(idx)"
                    # Aggiunge il punto al robot relativo al frame del link
                    add_coordinate!(robot, FramePoint(lnk, pt_offset); id=pt_id)
                    
                    # Collega questo punto a TUTTI gli ostacoli ROS
                    for (j, oid) in enumerate(obs_ids)
                        # Nota la nomenclatura adattata per evitare conflitti di ID
                        err_id = "$(pt_id)_O$(j)_Err"
                        spr_id = "$(pt_id)_O$(j)_Spr"
                        
                        add_coordinate!(vms, CoordDifference(".robot.$(pt_id)", ".virtual_mechanism.$oid"); id=err_id)
                        add_component!(vms, GaussianSpring(err_id; stiffness=-350.0, width=0.08); id=spr_id)
                    end
                end
            end
        end
        
        # Tip Attraction (Chain Tip -> Robot Start Position)
        add_coordinate!(vm, ConstCoord(robot_start_pos); id="Tip_Fix")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.Seg$(num_segs)_Pos", ".virtual_mechanism.Tip_Fix"); id="Tip_Err")
        add_component!(vms, LinearSpring(K_ATTR_GEN, "Tip_Err"); id="Tip_S")
        add_component!(vms, LinearDamper(5.0, "Tip_Err"); id="Tip_D")
        
        # Slider Drift Control , bring the slider towards the target
        add_coordinate!(vm, ConstCoord(SVector(0.0)); id="Sl_Zero")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.Slider_Q", ".virtual_mechanism.Sl_Zero"); id="Dr_Err")
        add_component!(vms, TanhSpring("Dr_Err"; max_force=8.0, stiffness=1050.0); id="Dr_S")
        add_component!(vms, LinearDamper(5.0, "Dr_Err"); id="Dr_D")
        
        # Feedback Spring: Pull Slider towards Robot's projected position
        state.rob_prog_ref = Ref(SVector(BAR_TOTAL_LEN))
        add_coordinate!(vm, ReferenceCoord(state.rob_prog_ref); id="Rob_P_Ref")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.Slider_Q", ".virtual_mechanism.Rob_P_Ref"); id="Fb_Err")
        add_component!(vms, TanhSpring("Fb_Err"; max_force=5.0, stiffness=1050.0); id="Fb_S")
        add_component!(vms, LinearDamper(5.0, "Fb_Err"); id="Fb_D")
        
        # Path Following Spring: Pull Robot TCP towards Slider Position
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.Slider_WPos", ".robot.TCP"); id="Path_E")
        add_component!(vms, TanhSpring("Path_E"; max_force=8.0, stiffness=1050.0); id="Path_S")
        add_component!(vms, LinearDamper(5.0, "Path_E"); id="Path_D")
        
        # Orientation Springs (Align Robot Grip with Virtual Triangle)
        for (k, tag) in enumerate(["P1", "P2", "P3"])
            add_coordinate!(vms, CoordDifference(".virtual_mechanism.Ref_$tag", ".robot.P_grip_$k"); id="Or_E$k")
            add_component!(vms, TanhSpring("Or_E$k"; max_force=3.0, stiffness=150.0); id="Or_S$k")
            add_component!(vms, LinearDamper(5.0, "Or_E$k"); id="Or_D$k")
        end
        
        # --- Phase 4: Control Cache Initialization ---
        # Build initial state vector for VMC
        y1, p1 = gen_angles[1]
        l1 = gen_lens[1]
        q_vm_vec = Float64[y1, 0.0, p1, l1]
        for i in 2:num_segs
            yi, pi = gen_angles[i]
            li = gen_lens[i]
            push!(q_vm_vec, yi, pi, li)
        end
        push!(q_vm_vec, BAR_TOTAL_LEN) # Slider Start

        println("[MAIN] Compiling VMS...")
        vms_compiled = compile(vms)

        println("[MAIN] Creating Control Cache...")
        control_cache = new_control_cache(vms_compiled, q_vm_vec, VMRobotControl.DEFAULT_GRAVITY)





        # =========================================================================
        # === SETUP AUTOMATICO MONITORAGGIO FORZE ===
        # =========================================================================
        println("[DEBUG] Inizializzazione monitoraggio forze...")
        # Inizializza con vettori vuoti di tipo Any e String
        monitor = ForceMonitor(Any[], String[])
        
        # Funzione helper corretta
        function add_trace!(mon::ForceMonitor, vms, name_pattern::String, description::String)
            # Itera sulla mappa degli ID del sistema compilato
            for (name, id) in vms.component_id_map
                # Cerca il pattern nel nome (es. ".virtual_mechanism.Dr_S")
                if occursin(name_pattern, name)
                    push!(mon.ids, id) # Ora funziona perché mon.ids accetta Any
                    push!(mon.names, description * ": " * name)
                end
            end
        end

        # --- Configurazione Tracce ---
        
        # 1. Slider -> Target
        add_trace!(monitor, vms_compiled, "Dr_S", "Slider->Target (Spring)")
        add_trace!(monitor, vms_compiled, "Dr_D", "Slider->Target (Damper)")

        # 2. Robot -> Slider
        add_trace!(monitor, vms_compiled, "Path_S", "Robot->Slider (Spring)")
        add_trace!(monitor, vms_compiled, "Path_D", "Robot->Slider (Damper)")

        # 3. Feedback
        add_trace!(monitor, vms_compiled, "Fb_S", "Feedback (Spring)")
        
        # 4. Segmenti Telescopici
        #for i in 1:num_segs
            #add_trace!(monitor, vms_compiled, "S$(i)_Spr", "Seg$(i) Extension (Spring)")
        #end

        # 5. Ostacoli (Repulsione)
        #for (name, id) in vms_compiled.component_id_map
            #if occursin(r"S\d+_O\d+_S", name) 
                #push!(monitor.ids, id)
                #push!(monitor.names, "Obs Chain: " * name)
            #end
            # Robot vs Ostacoli (escludendo quelli che iniziano per S)
            #if occursin(r"_O\d+_Spr", name) && !occursin(".virtual_mechanism.S", name)
                #push!(monitor.ids, id)
                #push!(monitor.names, "Obs Robot: " * name)
            #end
        #end

        println("[DEBUG] Trovati $(length(monitor.ids)) componenti da tracciare.")
        # Stampa la legenda
        println("\n=== LEGENDA DATI FORZE (/vmc/forces) ===")
        println("IDX 0: Time (Sec)")
        println("IDX 1: Time (Nanosec)")
        for (i, n) in enumerate(monitor.names)
            println("IDX $(i+1): $n")
        end
        println("========================================\n")






        # IDs for callback
        slider_id = get_compiled_coordID(control_cache, ".virtual_mechanism.Slider_Q")
        pivot_id = get_compiled_coordID(control_cache, ".virtual_mechanism.Pivot_Pos")
        tcp_id = get_compiled_coordID(control_cache, ".robot.TCP")
        seg_ids = [get_compiled_coordID(control_cache, ".virtual_mechanism.Seg$(i)_Pos") for i in 1:num_segs]
        
        ctrl_args = ControlArgs(
            state, gen_lens, num_segs, BAR_TOTAL_LEN,
            slider_id, pivot_id, tcp_id, seg_ids
        )

        # Define the control function closure
        control_func! = (cache, t, dt) -> my_control_callback(cache, t, ctrl_args, dt)

        dt = 0.001
        println("[MAIN] STARTING CONTROL LOOP @ 1kHz (approx)")
        
        viz_counter = 0
        VIZ_DECIMATION = 50 # Send to python node every 50ms (20Hz)
        
        t = 0.0
        while pyconvert(Bool, rclpy.ok())
            t_start = time()
            rclpy.spin_once(node, timeout_sec=0.0)
            
            # 1. Local Robot State Update
            q_r_curr = copy(state.q_robot)
            dq_r_curr = copy(state.dq_robot)

            # 2. Reference Update (Run control callback)
            control_func!(control_cache, t, dt)
            
            

            # 3. Control Step (Calculate Torques)
            torques = control_step!(control_cache, t, q_r_curr, dq_r_curr)
            
            



            # =================================================
            # === LOGGING SINCRONIZZATO (Time + Forze + Torque)
            # =================================================
            
            # --- ESTRAZIONE FORZE (Metodo Professore) ---
            # A. Ottieni Timestamp ROS (Il riferimento assoluto)
            ros_now = node.get_clock().now()
            
            # seconds_nanoseconds() restituisce una tupla Python (sec, nsec)
            # È un oggetto 'Py', quindi dobbiamo convertirlo esplicitamente
            time_tuple = ros_now.seconds_nanoseconds()
            
            # USARE pyconvert E INDICI 0-BASED (Python)
            t_sec = pyconvert(Float64, time_tuple[0])   # Indice 0 = Secondi
            t_nsec = pyconvert(Float64, time_tuple[1])  # Indice 1 = Nanosecondi

            force_payload = Float64[]
            push!(force_payload, t_sec)
            push!(force_payload, t_nsec)
            
            for id in monitor.ids
                # Metodo esatto del professore:
                # Usa la funzione interna _opspace_force passando l'oggetto dalla cache
                try
                    # Estrae il componente dalla cache usando l'ID
                    component_state = control_cache[id] 
                    
                    # Calcola la forza
                    f_val = VMRobotControl._opspace_force(control_cache, component_state)
                    
                    # Salva la norma (grandezza) della forza
                    push!(force_payload, norm(f_val))
                catch e
                    # Se fallisce (es. componente non supporta opspace_force), metti 0
                    push!(force_payload, 0.0) 
                end
            end

            # Pubblica
            msg_forces = std_msgs.Float64MultiArray()
            msg_forces.data = pylist(force_payload)
            pub_force_debug.publish(msg_forces)

            # =================================================




            # 4. Publish Torques
            msg_out = std_msgs.Float64MultiArray()
            msg_out.data = pylist(torques)
            pub_torques.publish(msg_out)
            
            # --- 5. Offloaded Visualization ---
            viz_counter += 1
            if viz_counter >= VIZ_DECIMATION
                publish_raw_chain_data(pub_chain_raw, control_cache, ctrl_args, node)
                viz_counter = 0
            end

            # Loop timing
            t += dt
            elapsed = time() - t_start
            if elapsed < dt
                sleep(dt - elapsed)
            end
        end
        
    catch e
        if e isa InterruptException
            println("\n[USER] Manual interruption.")
        else
            println("\n[FATAL ERROR] THE PROGRAM CRASHED WITH ERROR:")
            println("===================================================")
            showerror(stdout, e)
            println("\n===================================================")
            if !isnothing(Base.catch_backtrace())
                Base.show_backtrace(stdout, Base.catch_backtrace())
            end
        end
    finally
        println("[EXIT] Node Cleanup (ROS Context kept alive).")
        try
            # node.destroy_node() # Commented for safety if it crashes before creation
        catch
        end
    end
end

main()
